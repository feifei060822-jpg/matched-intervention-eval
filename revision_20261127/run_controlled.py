"""Run the controlled budget and state-history comparisons on new episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from formal_controlled_test import make_model
from official_liquid_state_audit import fit_scaler, generate_audit_trajectory, tensorize, train_model
from pilot_liquid_shift import seed_everything
from run_real import write_json

SYSTEMS = ("decay", "cubic")
MODELS = ("cfc_dt", "ltc_dt", "gru_dt", "lstm_dt")
SHIFTS = ("none", "timewarp", "observation", "dynamics", "conflict")
RATES = (0.0005, 0.001, 0.002)
VALID_SEEDS = (6151, 6152)
FIT_SEEDS = tuple(range(6101, 6121))
BUDGET = 2500
N_STEPS = 140
DRIFT = 70
STATES = ("carry", "reset", "period4", "period16", "window8")
WEIGHT_DECAY = 1e-5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trajectories(system, stage, shift="none", smoke=False):
    specs = {"train": (931000000, 48, 70), "validation": (932000000, 24, 70),
             "test": (933000000, 32, 140)}
    base, count, length = specs[stage]
    offset = SYSTEMS.index(system) * 100000
    if smoke:
        count = 2
    return [generate_audit_trajectory(system, shift, "strong", base + offset + i, length, 70)
            for i in range(count)]


def width_at_budget(family, scaler):
    def assess(width):
        count = sum(p.numel() for p in make_model(family, width, scaler.dt_mean).parameters())
        return abs(count - BUDGET), width, count
    _, width, params = min(assess(width) for width in range(4, 97))
    return width, params


def fit(family, width, scaler, x, y, seed, rate, steps):
    seed_everything(seed)
    model = make_model(family, width, scaler.dt_mean).to(x.device)
    start = time.perf_counter()
    trace = train_model(model, x, y, steps, 16, rate, seed, WEIGHT_DECAY)
    if x.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    model.eval()
    return model, elapsed, trace[-1]


@torch.inference_mode()
def predictions(model, x, state):
    n, length, dim = x.shape
    if state == "carry":
        return model(x)[0].cpu().numpy()
    if state in ("reset", "period4", "period16"):
        period = {"reset": 1, "period4": 4, "period16": 16}[state]
        missing = (-length) % period
        padded = torch.cat([x, x[:, -1:].expand(n, missing, dim)], dim=1) if missing else x
        batches = padded.reshape(-1, period, dim)
        out = [model(chunk)[0].cpu().numpy() for chunk in batches.split(256)]
        return np.concatenate(out).reshape(n, -1)[:, :length]
    # Window length eight, causal prefixes for the first seven predictions.
    window = 8
    starts = x.unfold(1, window, 1).transpose(-1, -2).reshape(-1, window, dim)
    last = [model(chunk)[0][:, -1].cpu().numpy() for chunk in starts.split(256)]
    initial = model(x[:, :window - 1])[0].cpu().numpy()
    return np.concatenate([initial, np.concatenate(last).reshape(n, -1)], axis=1)


def components(p, y, scale, state, shift, test_ids):
    rows = []
    windows = {"pre": slice(40, 70), "early": slice(70, 100), "late": slice(110, 140),
               "post": slice(70, 140)}
    for index, tr_seed in enumerate(test_ids):
        for window, span in windows.items():
            pred = p[index, span].astype(float) / scale
            true = y[index, span].astype(float) / scale
            mse = np.mean((pred - true) ** 2)
            power = np.mean(pred**2)
            cross = np.mean(pred * true)
            if not np.isfinite(mse) or not np.isclose(mse, power - 2 * cross + np.mean(true**2), atol=1e-10):
                raise ValueError("Invalid risk decomposition")
            rows.append({"trajectory": tr_seed, "shift": shift, "state": state, "window": window,
                         "nmse": float(mse), "pred_rms": float(np.sqrt(power)),
                         "pred_mean": float(pred.mean()), "pred_power": float(power),
                         "target_pred_mean": float(cross)})
    return rows


def main(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    result = HERE / "results" / "controlled" / ("smoke" if args.smoke else "formal") / args.system
    steps = 2 if args.smoke else 500
    train = trajectories(args.system, "train", smoke=args.smoke)
    validation = trajectories(args.system, "validation", smoke=args.smoke)
    tests = {shift: trajectories(args.system, "test", shift, args.smoke) for shift in SHIFTS}
    scaler = fit_scaler(train)
    x_tr, y_tr = tensorize(train, scaler, device)
    x_v, y_v = tensorize(validation, scaler, device)
    x_tests = {shift: tensorize(data, scaler, device)[0] for shift, data in tests.items()}
    np.testing.assert_array_equal(x_tests["none"], x_tests["conflict"])
    y_tests = {shift: np.stack([t.y for t in data]) for shift, data in tests.items()}
    test_ids = [x.seed for x in tests["none"]]
    np.testing.assert_array_equal(y_tests["none"][:, :DRIFT], y_tests["conflict"][:, :DRIFT])
    np.testing.assert_array_equal(y_tests["none"][:, DRIFT:], -y_tests["conflict"][:, DRIFT:])
    metadata = {"system": args.system, "device": "cpu", "cpu_threads": args.threads,
                "torch": torch.__version__, "ncps": version("ncps"), "numpy": np.__version__,
                "script_sha256": sha(Path(__file__)), "protocol_sha256": sha(HERE / "synthetic_protocol.md"),
                "generator_sha256": sha(ROOT / "src/official_liquid_state_audit.py"),
                "train_seeds": [x.seed for x in train], "validation_trajectories": [x.seed for x in validation],
                "test_trajectories": test_ids}
    stamp = result / "provenance.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != metadata:
        raise RuntimeError("Provenance mismatch in existing run directory")
    if not stamp.exists():
        write_json(stamp, metadata)
    baseline_path = result / "baselines.json"
    if not baseline_path.exists():
        baseline_rows = []
        for shift, data in tests.items():
            ys = y_tests[shift]
            baseline_rows.extend(components(np.zeros_like(ys), ys, scaler.x_std, "zero", shift, test_ids))
            baseline_rows.extend(components(np.stack([t.x_in for t in data]), ys, scaler.x_std,
                                            "last_value", shift, test_ids))
        write_json(baseline_path, baseline_rows)
    for family in (args.family if args.family else MODELS):
        width, params = width_at_budget(family, scaler)
        selected_path = result / family / "selection.json"
        if selected_path.exists():
            chosen = json.loads(selected_path.read_text(encoding="utf-8"))["selected_rate"]
        else:
            trials = []
            for rate in RATES:
                for seed in VALID_SEEDS:
                    model, duration, _ = fit(family, width, scaler, x_tr, y_tr, seed, rate, steps)
                    pred = predictions(model, x_v, "carry")
                    value = float(np.mean((pred[:, 5:] - y_v.numpy()[:, 5:]) ** 2))
                    trials.append({"seed": seed, "rate": rate, "mse": value, "train_seconds": duration})
            chosen = min(RATES, key=lambda r: (np.mean([t["mse"] for t in trials if t["rate"] == r]), r))
            write_json(selected_path, {"width": width, "parameters": params, "selected_rate": chosen, "trials": trials})
            print(f"validation {args.system} {family} n_params={params} lr={chosen}", flush=True)
        for seed in FIT_SEEDS[:1] if args.smoke else FIT_SEEDS:
            job_path = result / family / f"{seed}.json"
            if job_path.exists():
                continue
            model, duration, final_loss = fit(family, width, scaler, x_tr, y_tr, seed, chosen, steps)
            rows = []
            stationary = {}
            for shift in SHIFTS:
                state_names = STATES if shift in ("none", "conflict") else STATES[:2]
                for state in state_names:
                    if shift == "conflict":
                        yhat = stationary[state]
                    else:
                        yhat = predictions(model, x_tests[shift], state) * scaler.x_std + scaler.x_mean
                    if shift == "none":
                        stationary[state] = yhat
                    rows.extend(components(yhat, y_tests[shift], scaler.x_std, state, shift, test_ids))
            ckpt = job_path.with_suffix(".pt")
            tmp_file = ckpt.with_suffix(".pt.tmp")
            torch.save({"state_dict": model.state_dict(), "scaler": vars(scaler), "family": family,
                        "width": width, "seed": seed}, tmp_file)
            tmp_file.replace(ckpt)
            write_json(job_path, {"family": family, "system": args.system, "seed": seed,
                                  "train_seconds": duration, "training_loss": final_loss,
                                  "rate": chosen, "parameters": params, "width": width,
                                  "checkpoint_sha256": sha(ckpt), "rows": rows})
            print(f"controlled {args.system} {family} seed={seed} training={duration:.2f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("system", choices=SYSTEMS)
    cli.add_argument("--family", nargs="+", choices=MODELS)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
