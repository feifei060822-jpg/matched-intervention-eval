"""Causal supervised and entropy head updates on the lagged Electricity replay."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from river.forest import ARFClassifier
from scipy.special import expit
from threadpoolctl import threadpool_limits

from run_real import (
    CONFIG, HERE, SEEDS, chunks, electricity, factory, metrics, seed_everything,
    sha, train_torch, write_json,
)

OUT = HERE / "results" / "electricity_feedback"
RATES = (0.002, 0.02, 0.1)
DELAYS = (1, 5)
VALIDATION_SEEDS = (5151, 5152, 5153)


def labels(y, offset, phase):
    rng = np.random.default_rng([12861, offset, phase])
    return y, y ^ (rng.random(len(y)) < 0.1).astype(np.int64)


@torch.inference_mode()
def design(model, x):
    model.eval()
    h, _ = model.rnn(torch.from_numpy(x)[None])
    w = (model.head.weight[1] - model.head.weight[0]).numpy()
    b = (model.head.bias[1] - model.head.bias[0]).item()
    phi = np.c_[h[0].numpy().astype(float), np.ones(len(x))]
    return phi, np.r_[w, b]


def head(phi, w0, method, rate, y, delay):
    w = w0.copy()
    predictions = np.empty(len(phi))
    if method == "frozen":
        predictions[:] = expit(phi @ w)
    else:
        for t, row in enumerate(phi):
            value = row @ w
            p = expit(value)
            predictions[t] = p
            if method == "entropy":
                grad = -value*p*(1-p)*row
            else:
                j = t - delay + 1
                if j < 0:
                    continue
                old = phi[j]
                grad = (expit(old @ w)-y[j])*old
            w -= rate * grad / max(1.0, np.linalg.norm(grad))
    return np.stack([1-predictions, predictions], axis=1)


def fit_gru(x, y, train, config, seed, steps=None):
    seed_everything(seed)
    model = factory("gru", x.shape[1], int(config["hidden_width"]), 2)
    a, b = train
    xs, ys = chunks(x[a:b], y[a:b], 64)
    train_torch(model, xs, ys, steps or int(config["train_steps"]), 16, float(config["learning_rate"]),
                float(config["weight_decay"]), seed, torch.device("cpu"))
    return model.eval()


def load_gru(seed):
    path = HERE / "results/real/formal/electricity/lagged" / f"gru_{seed}.pt"
    if sha(path) != json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["checkpoint_sha256"]:
        raise ValueError("Wrong GRU checkpoint for lagged replay")
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    model = factory("gru", ckpt["dim"], ckpt["width"], ckpt["classes"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval()


def select(x, y, train, val, config, smoke):
    a, b = val
    val_y = y[a:b]
    differences = {method: {rate: [] for rate in RATES} for method in ("entropy", "sgd")}
    for seed in VALIDATION_SEEDS[:1] if smoke else VALIDATION_SEEDS:
        model = fit_gru(x, y, train, config, seed, 2 if smoke else None)
        phi, w = design(model, x[a:b])
        for rate in RATES:
            entropy = head(phi, w, "entropy", rate, None, 0)
            differences["entropy"][rate].append(metrics(val_y, entropy)["log_loss"])
            scores = [metrics(val_y, head(phi, w, "sgd", rate, o, d))["log_loss"]
                      for o in labels(val_y, a, 1) for d in DELAYS]
            differences["sgd"][rate].append(float(np.mean(scores)))
    selected = {method: min(RATES, key=lambda r: (np.mean(by_rate[r]), r))
                for method, by_rate in differences.items()}
    return {"selected": selected, "validation_log_loss": differences}


def forest_stream(initial, features, labels, delay):
    model = deepcopy(initial)
    out = np.empty((len(features), 2))
    for t, feat in enumerate(features):
        p = model.predict_proba_one(feat)
        out[t] = (p.get(0, 0.5), p.get(1, 0.5)) if not p else (p.get(0, 0.0), p.get(1, 0.0))
        j = t - delay + 1
        if j >= 0:
            model.learn_one(features[j], int(labels[j]))
    return out


def previous_label(released, d, prior):
    guess = np.r_[np.full(d, prior, dtype=np.int64), released[:len(released)-d]]
    return np.eye(2)[guess]*(1-2e-6) + 1e-6


def evaluate(x, y, train, blocks, seed, rates, config, smoke):
    a, b = train
    prefit = ARFClassifier(n_models=10, seed=seed)
    for xx, yy in zip(x[a:b], y[a:b]):
        prefit.learn_one(dict(enumerate(map(float, xx))), int(yy))
    gru = fit_gru(x, y, train, config, seed, 2) if smoke else load_gru(seed)
    majority = int(y[a:b].mean() >= 0.5)
    rows = []
    for block, (a, b) in enumerate(blocks, 1):
        phi, w = design(gru, x[a:b])
        target = y[a:b]
        row_dicts = [dict(enumerate(map(float, v))) for v in x[a:b]]
        for method in ("frozen", "entropy"):
            pred = head(phi, w, method, rates.get(method, 0), None, 0)
            rows.append({"block": block, "method": method, "delay": 0, "noise": "none",
                         **metrics(target, pred)})
        for d in DELAYS:
            for label_mode, observed in zip(("clean", "corrupted"), labels(target, a, 2)):
                predicted = {
                    "sgd": head(phi, w, "sgd", rates["sgd"], observed, d),
                    "arf": forest_stream(prefit, row_dicts, observed, d),
                    "previous_label": previous_label(observed, d, majority),
                }
                np.testing.assert_allclose(predicted["sgd"][:d], expit(phi[:d] @ w)[:, None] * np.array([-1, 1]) + np.array([1, 0]), atol=1e-11)
                for method, pred in predicted.items():
                    rows.append({"block": block, "method": method, "delay": d,
                                 "noise": label_mode, **metrics(target, pred)})
    return rows


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, train, val, blocks, _, _, _ = electricity("lagged")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))["selected"]["electricity"]["gru"]
    if args.smoke:
        val = (val[0], val[0]+80)
        blocks = [(a, a+80) for a, _ in blocks]
    out = OUT / ("smoke" if args.smoke else "formal")
    freeze = out / "rates.json"
    metadata = {"script_sha256": sha(Path(__file__)), "protocol_sha256": sha(HERE / "electricity_feedback_protocol.md")}
    stamp = out / "provenance.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != metadata:
        raise RuntimeError("Conflicting follow-up provenance")
    if not stamp.exists():
        write_json(stamp, metadata)
    if not freeze.exists():
        write_json(freeze, select(x, y, train, val, cfg, args.smoke))
    rates = json.loads(freeze.read_text(encoding="utf-8"))["selected"]
    for seed in SEEDS[:1] if args.smoke else SEEDS:
        dest = out / f"{seed}.json"
        if not dest.exists():
            start = time.perf_counter()
            rows = evaluate(x, y, train, blocks, seed, rates, cfg, args.smoke)
            write_json(dest, {"seed": seed, "rows": rows, "seconds": time.perf_counter() - start})
            print(f"electricity feedback seed={seed} complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    with threadpool_limits(limits=1):
        main(cli.parse_args())
