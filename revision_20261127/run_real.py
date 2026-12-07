"""Evaluate feature availability and label-run controls on the archived real streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from formal_real_hpo import factory
from pilot_liquid_shift import seed_everything
from real_stream_audit import (
    baseline_probabilities,
    chunks,
    load_gas,
    train_torch,
)

RESULTS = HERE / "results" / "real"
CONFIG = ROOT / "results/formal_real_hpo_v001/selected_configurations_frozen_20260722.json"
ELECTRICITY = ROOT / "data/real/river/Elec2/electricity.csv"
CALENDAR = ["date", "day", "period"]
MARKET = ["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
POLICIES = ("all_fields", "no_nswprice", "lagged")
FAMILIES = ("gru", "cfc", "lstm", "mlp", "ltc")
SEEDS = tuple(range(5101, 5121))
PERMUTATION_SEEDS = tuple(range(16051, 16056))
WINDOW = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    staging.replace(path)


def electricity(policy):
    frame = pd.read_csv(ELECTRICITY)
    if tuple(frame.columns) != tuple(CALENDAR + MARKET + ["class"]):
        raise ValueError("Unexpected River Elec2 columns")
    if len(frame) != 45312 or frame.isna().any().any() or set(frame["class"]) != {"UP", "DOWN"}:
        raise ValueError("Unexpected River Elec2 rows, missing fields or labels")
    target = frame["class"].eq("UP").to_numpy(dtype=np.int64)
    current = frame[CALENDAR + MARKET].astype(float).copy()
    if policy == "no_nswprice":
        current = current.drop(columns="nswprice")
    if policy == "lagged":
        current[MARKET] = current[MARKET].shift(1)
        np.testing.assert_array_equal(current[MARKET].to_numpy()[1:], frame[MARKET].to_numpy()[:-1])
    start, train_end, val_end = 1, 18126, 27188
    scaler = StandardScaler().fit(current.iloc[start:train_end])
    active = np.clip(scaler.transform(current.iloc[start:]), -10, 10).astype(np.float32)
    x = np.vstack([np.zeros((1, active.shape[1]), dtype=np.float32), active])
    blocks = [(27188, 31719), (31719, 36250), (36250, 40781), (40781, 45312)]
    return x, target, (start, train_end), (train_end, val_end), blocks, 2, 64, list(current.columns)


def gas():
    x, y, train, val, blocks, classes, length, _ = load_gas()
    if x.shape != (13910, 128) or not np.isfinite(x).all() or set(y) != set(range(6)):
        raise ValueError("Unexpected Gas Sensor Array Drift input")
    return x, y, train, val, blocks, classes, length, [f"sensor_{i}" for i in range(x.shape[1])]


def verify_gas_archive(reference):
    folder = ROOT / "data/real/uci_gas_sensor_drift"
    path = folder / "gas_sensor_array_drift_dataset.zip"
    if sha(path) != reference["archive_sha256"]:
        raise ValueError("Gas archive diverges from submitted provenance")
    extracted = {p.name: p for p in (folder / "extracted").rglob("batch*.dat")}
    with ZipFile(path) as archive:
        originals = {Path(name).name: name for name in archive.namelist() if name.endswith(".dat")}
        if set(originals) != set(extracted) or len(extracted) != 10:
            raise ValueError("Gas batch files do not match the archive")
        for name in extracted:
            if hashlib.sha256(archive.read(originals[name])).hexdigest() != sha(extracted[name]):
                raise ValueError(f"Gas extracted data mismatch {name}")


def metrics(y, probability):
    n_class = probability.shape[1]
    predicted = probability.argmax(axis=1)
    confusion = np.bincount(n_class * y + predicted, minlength=n_class**2).reshape(n_class, n_class)
    true_counts, predicted_counts = confusion.sum(axis=1), confusion.sum(axis=0)
    diagonal = confusion.diagonal()
    observed = true_counts > 0
    present = true_counts + predicted_counts > 0
    p_true = probability[np.arange(len(y)), y].astype(np.float64)
    out = {"balanced_accuracy": float(np.mean(diagonal[observed] / true_counts[observed])),
           "macro_f1": float(np.mean(2 * diagonal[present] / (true_counts + predicted_counts)[present])),
           "accuracy": float(diagonal.sum() / len(y)),
           "log_loss": float(-np.log(np.clip(p_true, np.finfo(probability.dtype).eps, 1.0)).mean())}
    if n_class == 2 and observed.all():
        out["auroc"] = float(roc_auc_score(y, probability[:, 1]))
    return out


def windowed(x):
    indices = np.maximum(0, np.arange(len(x))[:, None] - np.arange(WINDOW - 1, -1, -1))
    return x[indices].reshape(len(x), -1)


def orders(y, dataset, block):
    original = np.arange(len(y))
    labels = np.asarray(y)
    interventions = [("original", -1, original)]
    if dataset != "gas":
        return interventions
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    for draw in PERMUTATION_SEEDS:
        rng = np.random.default_rng(np.random.SeedSequence([draw, block, 1]))
        interventions.append(("permuted_batch", draw, rng.permutation(len(y))))
        rng = np.random.default_rng(np.random.SeedSequence([draw, block, 2]))
        permutation = original.copy()
        for begin, end in zip(starts[:-1], starts[1:]):
            rng.shuffle(permutation[begin:end])
        np.testing.assert_array_equal(labels, labels[permutation])
        np.testing.assert_array_equal(np.sort(permutation), original)
        interventions.append(("permuted_run", draw, permutation))
    return interventions


@torch.inference_mode()
def probabilities(model, x, order_list, state, device):
    if state == "carry":
        gathered = torch.from_numpy(np.stack([x[indices] for indices in order_list])).to(device)
        hx = None
        preds = []
        for start in range(0, gathered.shape[1], 256):
            logits, hx = model(gathered[:, start:start + 256], hx)
            preds.append(logits.softmax(-1).cpu().numpy())
        return np.concatenate(preds, axis=1)
    # In the reset case predictions depend only on each current input vector.
    gathered = torch.from_numpy(x).to(device)
    preds = []
    for start in range(0, len(x), 512):
        logits, _ = model(gathered[start:start + 512, None])
        preds.append(logits[:, 0].softmax(-1).cpu().numpy())
    original = np.concatenate(preds, axis=0)
    return np.stack([original[indices] for indices in order_list])


def evaluate(model, x, y, blocks, dataset, family, device):
    rows = []
    model.eval()
    for block, (start, end) in enumerate(blocks, 1):
        xb, yb = x[start:end], y[start:end]
        if family == "window_mlp":
            xb = windowed(xb)
        interventions = orders(yb, dataset, block)
        order_list = [o[2] for o in interventions]
        states = ("reset",) if family in ("mlp", "window_mlp") else ("carry", "reset")
        for state in states:
            predictions = probabilities(model, xb, order_list, state, device)
            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite stream probabilities")
            block_results = []
            for (order, draw, indices), pred in zip(interventions, predictions):
                block_results.append({"block": block, "count": len(yb), "order": order,
                                      "draw": draw, "state": state, **metrics(yb[indices], pred)})
            if state == "reset":
                if max(abs(r["macro_f1"] - block_results[0]["macro_f1"]) for r in block_results) > 1e-12:
                    raise ValueError("Reset aggregate changed after joint permutation")
            rows.extend(block_results)
    return rows


def deterministic(x, y, train, blocks, dataset, classes):
    a, b = train
    classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
    classifier.fit(x[a:b], y[a:b])
    rows = []
    for block, (start, end) in enumerate(blocks, 1):
        yb = y[start:end]
        p = classifier.predict_proba(x[start:end])
        base_prior = np.bincount(y[a:b], minlength=classes).argmax()
        for order, draw, indices in orders(yb, dataset, block):
            prior_input = np.asarray([base_prior], dtype=np.int64)
            previous = baseline_probabilities("previous_label", prior_input, yb, classes, indices)
            for name, pred in (("logistic", p[indices]), ("previous_label", previous)):
                rows.append({"family": name, "block": block, "count": len(yb),
                             "order": order, "draw": draw, **metrics(yb[indices], pred)})
    return rows


def schedule(group):
    if group == "gas":
        return [("gas", "original_fields", model) for model in FAMILIES]
    return [("electricity", policy, "gru") for policy in POLICIES] + [
        ("electricity", "lagged", model) for model in (*FAMILIES[1:], "window_mlp")]


def main(args):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    manifest = json.loads((ROOT / "data/real/manifest.json").read_text(encoding="utf-8"))
    if sha(ELECTRICITY) != manifest["datasets"][0]["sha256"]:
        raise ValueError("Elec2 CSV diverges from archived provenance")
    if args.group == "gas":
        verify_gas_archive(manifest["datasets"][1])
    configs = json.loads(CONFIG.read_text(encoding="utf-8"))["selected"]
    dest = RESULTS / ("smoke_final" if args.smoke else "formal") / args.group
    provenance = {"torch": torch.__version__, "numpy": np.__version__, "ncps": version("ncps"),
                  "pandas": pd.__version__, "sklearn": version("scikit-learn"),
                  "device": args.device, "dataset_sha256": manifest["datasets"][0 if args.group == "electricity" else 1].get(
                      "sha256" if args.group == "electricity" else "archive_sha256"),
                  "config_sha256": sha(CONFIG), "protocol_sha256": sha(HERE / "real_protocol.md"),
                  "script_sha256": sha(Path(__file__)), "seeds": SEEDS,
                  "permutation_seeds": PERMUTATION_SEEDS}
    stamp = dest / "provenance.json"
    if stamp.exists():
        if json.loads(stamp.read_text(encoding="utf-8")) != json.loads(json.dumps(provenance)):
            raise RuntimeError("Completed jobs require matching code, device, data and protocol hashes")
    else:
        write_json(stamp, provenance)
    inputs = {}
    for dataset, policy, family in schedule(args.group):
        if args.family and family not in args.family:
            continue
        if policy not in inputs:
            inputs[policy] = electricity(policy) if dataset == "electricity" else gas()
        x, y, train, val, blocks, classes, sequence_length, columns = inputs[policy]
        if args.smoke:
            blocks = [(begin, min(begin + 64, end)) for begin, end in blocks]
        output = dest / policy
        baseline_path = output / "baselines.json"
        if not baseline_path.exists():
            write_json(baseline_path, deterministic(x, y, train, blocks, dataset, classes))
        model_name = "mlp" if family == "window_mlp" else family
        cfg = configs[dataset][model_name]
        width = int(cfg["hidden_width"])
        train_x = x[slice(*train)]
        if family == "window_mlp":
            train_x = windowed(train_x)
            target = (x.shape[1] + 1 + classes) * width
            width = max(1, round(target / (train_x.shape[1] + 1 + classes)))
        x_fit, y_fit = chunks(train_x, y[slice(*train)], sequence_length)
        for seed in SEEDS[:1] if args.smoke else SEEDS:
            output_path = output / f"{family}_{seed}.json"
            if output_path.exists():
                continue
            seed_everything(seed)
            model = factory(model_name, x_fit.shape[-1], width, classes).to(device)
            update_count = 2 if args.smoke else int(cfg["train_steps"])
            start = time.perf_counter()
            trace = train_torch(model, x_fit, y_fit, update_count, 16, float(cfg["learning_rate"]),
                                float(cfg["weight_decay"]), seed, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            training_time = time.perf_counter() - start
            rows = evaluate(model, x, y, blocks, dataset, family, device)
            checkpoint = output_path.with_suffix(".pt")
            temporary = checkpoint.with_suffix(".pt.tmp")
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "family": family, "width": width, "dim": x_fit.shape[-1],
                        "classes": classes, "seed": seed}, temporary)
            temporary.replace(checkpoint)
            write_json(output_path, {"dataset": dataset, "policy": policy, "family": family,
                                    "seed": seed, "width": width, "columns": columns,
                                    "params": sum(p.numel() for p in model.parameters()),
                                    "updates": update_count, "train_seconds": training_time,
                                    "training_loss": trace[-1], "rows": rows,
                                    "checkpoint_sha256": sha(checkpoint)})
            print(f"{dataset} {policy} {family} seed={seed} training={training_time:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("electricity", "gas"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--family", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
