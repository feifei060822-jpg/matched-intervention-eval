"""Replay archived backbones with new causal feedback schedules and update rules."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from official_liquid_state_audit import AuditScaler, generate_audit_trajectory
from online_feedback_control import data as archived_data, features, online as archived_online
from run_controlled import SYSTEMS, sha
from run_real import write_json

ARCHIVE = ROOT / "results/online_feedback_control_v001"
OUT = HERE / "results/feedback"
FAMILIES = ("cfc", "gru")
TRAIN_SEEDS = tuple(range(4101, 4121))
VALID_SEEDS = (3011, 3023, 3037)
SCENARIOS = ("persistent", "abrupt", "gradual", "rapid")
NOISES = ("clean", "feedback_noise", "observation_noise")
DELAYS = (1, 5, 15)
SETTINGS = {"sgd": (0.025, 0.10, 0.25), "rls": (0.90, 0.97, 0.995), "state": (0.90, 0.97, 0.995)}
SCORED = {"pre": slice(20, 70), "post": slice(70, 140), "early": slice(70, 90), "late": slice(110, 140)}


def load(system, family, stage, seed):
    from official_liquid_state_audit import DiscreteForecaster, OfficialLiquidForecaster

    path = ARCHIVE / stage / "checkpoints" / f"{system}_{family}_{seed}.pt"
    with (ARCHIVE / stage / "training.csv").open(encoding="utf-8-sig", newline="") as stream:
        ledger = {int(r["seed"]): r["checkpoint_sha256"] for r in csv.DictReader(stream)
                  if r["system"] == system and r["family"] == family}
    if sha(path) != ledger[seed]:
        raise ValueError(f"Checkpoint hash mismatch: {system} {family} {seed}")
    digest = ledger[seed]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["protocol_sha256"] != sha(ROOT / "protocol/online_feedback_control_v001.md"):
        raise ValueError("Checkpoint protocol mismatch")
    scaler = AuditScaler(**ckpt["scaler"])
    model = (OfficialLiquidForecaster("cfc", 16, scaler.dt_mean) if family == "cfc"
             else DiscreteForecaster("gru", 16))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval(), scaler, digest


def make_base(system, stage, smoke):
    start, n = (936000000, 24) if stage == "validation" else (937000000, 48)
    start += SYSTEMS.index(system) * 100000
    clean = [generate_audit_trajectory(system, "none", "mild", start + j, 140, 140)
             for j in range(3 if smoke else n)]
    noisy = [replace(t, x_in=(t.x_in + np.random.default_rng([t.seed, 49]).normal(0, 0.12, len(t.y))).astype(np.float32))
             for t in clean]
    return clean, noisy


def build_scenario(z, base, scenario, noise):
    t = np.arange(z.shape[-1])
    if scenario == "persistent":
        m = np.ones_like(t)
    elif scenario == "abrupt":
        m = np.where(t < 70, 1, -1)
    elif scenario == "gradual":
        m = np.clip(1 - 2 * (t-56)/28, -1, 1)
    else:
        m = np.where(t < 70, 1, 2 * (((t - 70) // 12) % 2) - 1)
    truth = np.stack([-z * m, z * m])
    observed = truth.copy()
    if noise == "feedback_noise":
        for j, tr in enumerate(base):
            observed[:, j] += np.random.default_rng([tr.seed, 211]).normal(0, 0.25, (2, len(t)))
    return truth, observed


def replay(phi, w0, labels, method, setting, delay, *, mute=None, trace=False):
    n, length, d = phi.shape
    if labels.shape != (2, n, length):
        raise ValueError("Expected paired trajectories")
    w = np.broadcast_to(w0, (2, n, d)).copy()
    if method == "rls":
        cov = np.broadcast_to(0.1*np.eye(d), (2, n, d, d)).copy()
    sums_a, sums_b = np.ones((2, n)), np.ones((2, n))
    base = phi @ w0
    preds = np.empty_like(labels)
    events = []
    for t in range(length):
        if method == "state":
            preds[:, :, t] = np.clip(sums_a / sums_b, -1.5, 1.5) * base[:, t]
        else:
            preds[:, :, t] = np.einsum("pnd,nd->pn", w, phi[:, t])
        j = t - delay + 1
        if method == "frozen" or j < 0 or j == mute:
            continue
        target, feature = labels[:, :, j], phi[:, j]
        if method == "state":
            sums_a = setting * sums_a + base[:, j] * target
            sums_b = setting * sums_b + base[:, j]**2
        else:
            diff = target - np.einsum("pnd,nd->pn", w, feature)
            if method in ("sgd", "proxy"):
                grad = 2 * diff[..., None] * feature
                grad /= np.maximum(np.linalg.norm(grad, axis=-1, keepdims=True), 1.0)
                w += setting * grad
            else:
                gain = np.einsum("pnab,nb->pna", cov, feature)
                denom = setting + np.einsum("pna,na->pn", gain, feature)
                cov = (cov - np.einsum("pna,pnb->pnab", gain, gain)/denom[..., None, None])/setting
                w += gain * (diff/denom)[..., None]
        if trace:
            events.append({"delay": delay, "prediction_index": t, "released_target_index": j,
                           "earliest_affected_index": t + 1, "prediction": float(preds[0, 0, t]),
                           "released_target": float(target[0, 0]),
                           "readout_displacement": float(np.linalg.norm(w[0, 0] - w0))})
    if not np.isfinite(preds).all():
        raise ValueError("Nonfinite feedback prediction")
    return preds, events


def archived_trace(out):
    model, scaler, ckpt = load("decay", "cfc", "test", 4101)
    phi, w0, z, proxy = features(model, archived_data("decay", "test"), scaler)
    labels = np.stack([-z, z])
    with (ARCHIVE / "test/cell_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        original = {r["arm"]: float(r["late_risk"]) for r in csv.DictReader(stream)
                    if (r["system"], r["family"], int(r["seed"])) == ("decay", "cfc", 4101)}
    trace = []
    for delay in (1, 5):
        arm = f"label_delay{delay}"
        old_err, old_predictions, _, _ = archived_online(phi, w0, z, proxy, arm, 0.1)
        new_predictions, events = replay(phi, w0, labels, "sgd", 0.1, delay, trace=True)
        muted, _ = replay(phi, w0, labels, "sgd", 0.1, delay, mute=0)
        np.testing.assert_allclose(old_predictions, new_predictions, atol=1e-11)
        observed = float(old_err[..., 110:].mean() / (z[:, 110:]**2).mean())
        np.testing.assert_allclose(observed, original[arm], rtol=2e-6, atol=1e-8)
        np.testing.assert_array_equal(new_predictions[..., :delay], muted[..., :delay])
        changed = np.flatnonzero(new_predictions[0, 0] != muted[0, 0])
        if not len(changed) or changed[0] != delay:
            raise ValueError("First-label deletion test did not match causal timing")
        for event in events[:5]:
            next_t = event["earliest_affected_index"]
            event["next_prediction"] = float(new_predictions[0, 0, next_t])
            event["next_prediction_with_first_label_withheld"] = float(muted[0, 0, next_t])
        trace.append({"delay": delay, "first_changed_prediction_index": int(changed[0]),
                      "first_label_deletion_delta": float(new_predictions[0, 0, delay] - muted[0, 0, delay]),
                      "late_risk_replayed": observed, "late_risk_archived": original[arm], "events": events[:5]})
    write_json(out / "archived_delay_trace.json", {"system": "decay", "family": "cfc", "training_seed": 4101,
               "trajectory_seed": 920000000, "regime": -1, "checkpoint_sha256": ckpt, "trace": trace})


def validation(system, base, noisy, smoke):
    trials = {method: {setting: [] for setting in grid} for method, grid in SETTINGS.items()}
    for family in FAMILIES:
        for seed in VALID_SEEDS[:1] if smoke else VALID_SEEDS:
            model, scaler, _ = load(system, family, "validation", seed)
            all_features = {"clean": features(model, base, scaler), "noisy": features(model, noisy, scaler)}
            totals = {method: {s: [] for s in grid} for method, grid in SETTINGS.items()}
            for case in SCENARIOS:
                for noise in NOISES:
                    phi, w, z, _ = all_features["noisy" if noise == "observation_noise" else "clean"]
                    truth, observed = build_scenario(z, base, case, noise)
                    for delay in DELAYS:
                        sl = SCORED["post"]
                        denom = float((truth[..., sl]**2).mean())
                        for method, grid in SETTINGS.items():
                            for setting in grid:
                                pred, _ = replay(phi, w, observed, method, setting, delay)
                                totals[method][setting].append(float(((pred[..., sl]-truth[..., sl])**2).mean()/denom))
            for method, grid in SETTINGS.items():
                for setting in grid:
                    trials[method][setting].append({"family": family, "seed": seed,
                                                    "score": float(np.mean(totals[method][setting]))})
    selected = {}
    for method, grid in SETTINGS.items():
        selected[method] = min(grid, key=lambda s: (np.mean([r["score"] for r in trials[method][s]]), s))
    return selected, trials


def score_band(truth, prediction):
    return {window: (((truth[..., sl] - prediction[..., sl])**2).mean(axis=(0, 2))
                     / float((truth[..., sl]**2).mean())).tolist() for window, sl in SCORED.items()}


def formal(system, base, noisy, selected, family, seed):
    model, scaler, ckpt = load(system, family, "test", seed)
    phi_clean, w, z, p_clean = features(model, base, scaler)
    phi_noisy, _, nz, p_noisy = features(model, noisy, scaler)
    np.testing.assert_array_equal(z, nz)
    rows = []
    for case in SCENARIOS:
        for noise in NOISES:
            phi, proxy = (phi_noisy, p_noisy) if noise == "observation_noise" else (phi_clean, p_clean)
            truth, observed = build_scenario(z, base, case, noise)
            for name in ("frozen", "proxy"):
                proxy_targets = np.broadcast_to(proxy, truth.shape)
                pred, _ = replay(phi, w, proxy_targets, name, 0.1, 1)
                np.testing.assert_array_equal(pred[0], pred[1])
                risk = score_band(truth, pred)
                if np.min(risk["post"]) < -1e-12 or np.mean(risk["post"]) < 1-1e-12:
                    raise ValueError("History-only prediction violates paired risk floor")
                rows.append({"scenario": case, "noise": noise, "method": name, "delay": 0, "risk": risk})
            for delay in DELAYS:
                for method, setting in selected.items():
                    pred, _ = replay(phi, w, observed, method, setting, delay)
                    np.testing.assert_array_equal(pred[0, :, :delay], pred[1, :, :delay])
                    rows.append({"scenario": case, "noise": noise, "method": method, "delay": delay,
                                 "risk": score_band(truth, pred)})
    return {"system": system, "family": family, "seed": seed, "checkpoint_sha256": ckpt, "rows": rows}


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = OUT / ("smoke" if args.smoke else "formal") / args.system
    if args.system == "decay" and not (out / "archived_delay_trace.json").exists():
        archived_trace(out)
    train, train_noisy = make_base(args.system, "validation", args.smoke)
    test, test_noisy = make_base(args.system, "test", args.smoke)
    provenance = {"system": args.system, "protocol_sha256": sha(HERE / "feedback_protocol.md"),
                  "script_sha256": sha(Path(__file__)), "torch": torch.__version__, "numpy": np.__version__,
                  "formal_trajectories": [tr.seed for tr in test], "validation_trajectories": [tr.seed for tr in train]}
    stamp = out / "provenance.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != provenance:
        raise RuntimeError("Provenance mismatch in a resumed feedback run")
    if not stamp.exists():
        write_json(stamp, provenance)
    selected_path = out / "selected.json"
    if not selected_path.exists():
        selected, trials = validation(args.system, train, train_noisy, args.smoke)
        write_json(selected_path, {"settings": selected, "validation_scores": trials})
    selected = json.loads(selected_path.read_text(encoding="utf-8"))["settings"]
    print(f"{args.system} feedback settings {selected}", flush=True)
    for seed in TRAIN_SEEDS[:1] if args.smoke else TRAIN_SEEDS:
        for family in FAMILIES:
            path = out / f"{family}_{seed}.json"
            if not path.exists():
                write_json(path, formal(args.system, test, test_noisy, selected, family, seed))
                print(f"feedback {args.system} {family} seed={seed}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("system", choices=SYSTEMS)
    cli.add_argument("--smoke", action="store_true")
    with threadpool_limits(limits=1):
        main(cli.parse_args())
