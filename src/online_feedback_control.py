"""Prespecified causal delayed-label versus history-only readout update control."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from official_liquid_state_audit import (
    DiscreteForecaster, OfficialLiquidForecaster, fit_scaler,
    generate_audit_trajectory, seed_everything, train_model,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/online_feedback_control_v001"
PROTOCOL = ROOT / "protocol/online_feedback_control_v001.md"
SELECTION_SEEDS = [3011, 3023, 3037]
TEST_SEEDS = list(range(4101, 4121))
RATES = [0.005, 0.02, 0.05, 0.1, 0.2]
SYSTEMS = ["decay", "cubic"]
FAMILIES = ["cfc", "gru"]
ARMS = ["frozen", "input_proxy", "label_delay1", "label_delay5"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def data(system, phase):
    offset = 0 if system == "decay" else 100000
    count, length, start = (48, 80, 900000000) if phase == "train" else (
        16, 140, 910000000 if phase == "validation" else 920000000)
    return [generate_audit_trajectory(system, "none", "mild", start + offset + i,
                                     length, length) for i in range(count)]


def train(system, family, seed, phase):
    seed_everything(seed)
    base = data(system, "train")
    scaler = fit_scaler(base)
    x = torch.from_numpy(np.stack([scaler.inputs(t) for t in base]))
    y = torch.from_numpy(np.stack([scaler.targets(t) for t in base]))
    model = (OfficialLiquidForecaster("cfc", 16, scaler.dt_mean)
             if family == "cfc" else DiscreteForecaster("gru", 16))
    started = time.perf_counter()
    loss = train_model(model, x, y, 500, 24, 0.002, seed)
    elapsed = time.perf_counter() - started
    checkpoint = OUT / phase / "checkpoints" / f"{system}_{family}_{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "scaler": vars(scaler),
                "system": system, "family": family, "seed": seed,
                "protocol_sha256": digest(PROTOCOL)}, checkpoint)
    model.eval()
    return model, scaler, {"system": system, "family": family, "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "online_parameters_per_episode": 17, "training_seconds": elapsed,
        "final_training_loss": loss[-1], "checkpoint_sha256": digest(checkpoint)}


def features(model, base, scaler):
    x = torch.from_numpy(np.stack([scaler.inputs(t) for t in base]))
    with torch.no_grad():
        if model.kind == "cfc":
            dt = (x[..., -1] * model.dt_reference).unsqueeze(-1)
            spans = dt.expand(*dt.shape[:-1], model.hidden)
            hidden, _ = model.rnn(x[..., :model.feature_dim], timespans=spans)
        else:
            hidden, _ = model.rnn(x)
        pred, _ = model(x)
        from_hidden = model.head(hidden).squeeze(-1)
        if not torch.equal(pred, from_hidden):
            raise AssertionError("Backbone feature extraction changed prediction")
    h = hidden.cpu().numpy().astype(np.float64)
    phi = np.concatenate([h, np.ones((*h.shape[:2], 1))], axis=2)
    w = np.concatenate([model.head.weight.detach().cpu().numpy().ravel(),
                        model.head.bias.detach().cpu().numpy().ravel()]).astype(np.float64)
    z = np.stack([scaler.targets(t) for t in base]).astype(np.float64)
    proxy = x[..., 0].cpu().numpy().astype(np.float64)
    return phi, w, z, proxy


def online(phi, w0, z, proxy, arm, rate):
    # Independent episode readouts, never a minibatch-averaged deployment update.
    n, length, dim = phi.shape
    weights = np.broadcast_to(w0, (2, n, dim)).copy()
    targets = np.stack([-z, z])
    preds = np.empty_like(targets)
    count = 0
    feedback_log = []
    for t in range(length):
        preds[:, :, t] = np.einsum("rni,ni->rn", weights, phi[:, t])
        if arm == "frozen":
            continue
        delay = 5 if arm == "label_delay5" else 1
        index = t - delay + 1
        if index < 0:
            continue
        if arm == "input_proxy":
            objective = np.broadcast_to(proxy[:, index], (2, n))
        else:
            objective = targets[:, :, index]
            feedback_log.append((index, t, t + 1))
        current = np.einsum("rni,ni->rn", weights, phi[:, index])
        grad = 2 * (current - objective)[..., None] * phi[None, :, index, :]
        norms = np.linalg.norm(grad, axis=-1, keepdims=True)
        grad /= np.maximum(norms, 1.0)
        weights -= rate * grad
        count += 1
    if not np.isfinite(preds).all() or not np.isfinite(weights).all():
        raise AssertionError("Non-finite deployment values")
    if arm in ("frozen", "input_proxy"):
        if not np.array_equal(preds[0], preds[1]):
            raise AssertionError("History-only predictions depend on hidden regime")
        if not np.array_equal(weights[0], weights[1]):
            raise AssertionError("History-only updates depend on hidden regime")
    for target_index, arrival, first_affected in feedback_log:
        if target_index > arrival or first_affected != arrival + 1:
            raise AssertionError("Noncausal feedback")
    error = (preds - targets) ** 2
    for sl in (slice(5, length), slice(5, 35), slice(length - 30, length)):
        if arm in ("frozen", "input_proxy"):
            if error[..., sl].mean() + 1e-12 < (z[:, sl] ** 2).mean():
                raise AssertionError("History-only arm violated exact paired bound")
    return error, preds, np.linalg.norm(weights - w0, axis=-1), count


def metrics(phi, w0, z, proxy, arm, rate, system, family, seed):
    error, pred, displacement, updates = online(phi, w0, z, proxy, arm, rate)
    windows = {"whole": slice(5, 140), "early": slice(5, 35), "late": slice(110, 140)}
    cell, episodes = {}, []
    for name, sl in windows.items():
        bound = (z[:, sl] ** 2).mean()
        cell[name + "_risk"] = float(error[..., sl].mean() / bound)
        cell[name + "_bound"] = float(bound)
    cell.update(system=system, family=family, seed=seed, arm=arm, rate=rate,
                updates_per_episode=updates,
                parameter_displacement=float(displacement.mean()),
                pair_prediction_separation=float(np.abs(pred[1, :, 5:] - pred[0, :, 5:]).mean()))
    for r in range(2):
        for episode in range(z.shape[0]):
            row = dict(system=system, family=family, seed=seed, arm=arm,
                       episode=episode, regime=-1 if r == 0 else 1,
                       updates=updates, parameter_displacement=float(displacement[r, episode]))
            for name, sl in windows.items():
                row[name + "_mse"] = float(error[r, episode, sl].mean())
                row[name + "_bound"] = float((z[episode, sl] ** 2).mean())
            episodes.append(row)
    steps = [dict(system=system, family=family, seed=seed, arm=arm, step=t,
                  paired_mse=float(error[:, :, t].mean()),
                  no_feedback_bound=float((z[:, t] ** 2).mean())) for t in range(140)]
    return cell, episodes, steps


def run_validation():
    if (OUT / "selected_config.json").exists():
        raise RuntimeError("Selected config already frozen; do not overwrite")
    rows, training = [], []
    started = time.perf_counter()
    for system in SYSTEMS:
        for family in FAMILIES:
            for seed in SELECTION_SEEDS:
                model, scaler, info = train(system, family, seed, "validation")
                training.append(info)
                values = features(model, data(system, "validation"), scaler)
                for rate in RATES:
                    row, _, _ = metrics(*values, "label_delay1", rate, system, family, seed)
                    rows.append(row)
                write_csv(OUT / "validation/selection.csv", rows)
                write_csv(OUT / "validation/training.csv", training)
                print(f"validation {system} {family} seed={seed} completed", flush=True)
    losses = {rate: float(np.mean([r["late_risk"] for r in rows if r["rate"] == rate]))
              for rate in RATES}
    selected = min(RATES, key=lambda rate: (losses[rate], rate))
    freeze = dict(protocol_sha256=digest(PROTOCOL), source_sha256=digest(__file__),
                  generator_sha256=digest(ROOT / "src/official_liquid_state_audit.py"),
                  selection_seeds=SELECTION_SEEDS, formal_seeds=TEST_SEEDS,
                  selection_mean_late_risk=losses, online_rate=selected,
                  elapsed_seconds=time.perf_counter()-started,
                  formal_test_outcomes_inspected=False)
    write_json(OUT / "selected_config.json", freeze)
    print(json.dumps(freeze, indent=2), flush=True)


def run_test():
    freeze = json.loads((OUT / "selected_config.json").read_text(encoding="utf-8"))
    if freeze["protocol_sha256"] != digest(PROTOCOL) or freeze["source_sha256"] != digest(__file__):
        raise AssertionError("Design/source changed after selection freeze")
    rate = freeze["online_rate"]
    if (OUT / "test/cell_metrics.csv").exists():
        raise RuntimeError("Test results already exist; use a new version, not overwrite")
    rows, episodes, steps, training = [], [], [], []
    started = time.perf_counter()
    for system in SYSTEMS:
        for family in FAMILIES:
            for seed in TEST_SEEDS:
                model, scaler, info = train(system, family, seed, "test")
                training.append(info)
                values = features(model, data(system, "test"), scaler)
                for arm in ARMS:
                    row, per_episode, per_step = metrics(*values, arm, rate, system, family, seed)
                    rows.append(row); episodes.extend(per_episode); steps.extend(per_step)
                write_csv(OUT / "test/cell_metrics.csv", rows)
                write_csv(OUT / "test/training.csv", training)
                print(f"test {system} {family} seed={seed} completed ({len(training)}/80)", flush=True)
    write_csv(OUT / "test/episode_metrics.csv", episodes)
    write_csv(OUT / "test/step_metrics.csv", steps)
    report = dict(complete=True, formal_training_fits=len(training),
                  cell_rows=len(rows), episode_rows=len(episodes), step_rows=len(steps),
                  elapsed_seconds=time.perf_counter()-started,
                  invariants_passed=["causal label timing", "independent episode heads",
                    "identical no-feedback regime predictions", "paired no-feedback risk bound",
                    "finite predictions", "frozen feature extraction"],
                  python=sys.version, platform=platform.platform(), torch=torch.__version__,
                  ncps=version("ncps"), numpy=np.__version__, scipy=version("scipy"),
                  device="cpu", torch_threads=torch.get_num_threads(),
                  online_rate=rate, freeze_sha256=digest(OUT/"selected_config.json"),
                  protocol_sha256=digest(PROTOCOL), source_sha256=digest(__file__))
    write_json(OUT / "test/run_report.json", report)
    analyze()
    print(json.dumps(report, indent=2), flush=True)


def bootstrap(values, seed=20261001):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = arr[rng.integers(0, len(arr), (10000, len(arr)))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)


def analyze():
    with (OUT / "test/cell_metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 320:
        raise AssertionError("Incomplete formal cells")
    index = {(r["system"], r["family"], int(r["seed"]), r["arm"]): r for r in rows}
    if len(index) != 320:
        raise AssertionError("Duplicate formal cells")
    primary, seed_rows = [], []
    for name, comparator in [("P1", "frozen"), ("P2", "input_proxy")]:
        differences = []
        for seed in TEST_SEEDS:
            delta = np.mean([float(index[system, family, seed, "label_delay1"]["late_risk"])
                            - float(index[system, family, seed, comparator]["late_risk"])
                            for system in SYSTEMS for family in FAMILIES])
            differences.append(delta)
            seed_rows.append(dict(contrast=name, seed=seed, difference=float(delta)))
        exact = len(set(abs(float(d)) for d in differences)) == 20 and not any(d == 0 for d in differences)
        test = wilcoxon(differences, alternative="two-sided", method="exact" if exact else "approx")
        mean, lo, hi = bootstrap(differences)
        primary.append(dict(contrast=name, definition=f"label_delay1 minus {comparator}",
                            n=20, mean_difference=mean, ci_low=lo, ci_high=hi,
                            p_raw=float(test.pvalue), exact=exact,
                            negative_seeds=sum(d < 0 for d in differences)))
    ordered = sorted(range(2), key=lambda i: primary[i]["p_raw"])
    running = 0.0
    for rank, i in enumerate(ordered):
        running = max(running, (2-rank)*primary[i]["p_raw"])
        primary[i]["p_holm"] = min(1.0, running)
    summaries = []
    for system in SYSTEMS:
        for family in FAMILIES:
            for arm in ARMS:
                selected = [index[system, family, seed, arm] for seed in TEST_SEEDS]
                row = dict(system=system, family=family, arm=arm, n=20)
                for window in ("whole", "early", "late"):
                    mean, lo, hi = bootstrap([float(r[window+"_risk"]) for r in selected])
                    row[window+"_mean"] = mean; row[window+"_ci_low"] = lo; row[window+"_ci_high"] = hi
                row["parameter_displacement"] = np.mean([float(r["parameter_displacement"]) for r in selected]).item()
                row["prediction_separation"] = np.mean([float(r["pair_prediction_separation"]) for r in selected]).item()
                summaries.append(row)
    write_csv(OUT / "analysis/primary_seed_differences.csv", seed_rows)
    write_csv(OUT / "analysis/primary_contrasts.csv", primary)
    write_csv(OUT / "analysis/cell_summary.csv", summaries)
    write_json(OUT / "analysis/analysis_report.json", dict(primary=primary,
        inferential_unit="training seed on fixed simulated episodes", bootstrap_draws=10000,
        bootstrap_seed=20261001, primary_family_size=2, cell_summaries_descriptive=True,
        cell_metrics_sha256=digest(OUT/"test/cell_metrics.csv")))


def self_test():
    phi = np.array([[[1.0, 1.0]] * 8])
    w = np.array([0.25, 0.0]); z = np.ones((1, 8)); proxy = np.zeros((1, 8))
    for arm in ARMS:
        error, pred, change, count = online(phi, w, z, proxy, arm, 0.1)
        if arm == "input_proxy" and not np.all(change > 0):
            raise AssertionError("Proxy must genuinely update toy parameters")
    for delay_arm, protected in [("label_delay1", 1), ("label_delay5", 5)]:
        _, reference, _, _ = online(phi, w, z, proxy, delay_arm, 0.1)
        altered = z.copy(); altered[:, 0] = 100
        _, changed, _, _ = online(phi, w, altered, proxy, delay_arm, 0.1)
        if not np.array_equal(reference[:, :, :protected], changed[:, :, :protected]):
            raise AssertionError("A future label changed a protected prediction")
    print("Causal timing and paired-bound toy self-tests passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["self-test", "validation", "test", "analyze"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    {"self-test": self_test, "validation": run_validation,
     "test": run_test, "analyze": analyze}[args.phase]()
