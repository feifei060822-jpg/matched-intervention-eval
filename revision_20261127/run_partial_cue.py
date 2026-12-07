"""Fit shared cue-aware recurrent models across a reliability range."""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from official_liquid_state_audit import (
    DiscreteForecaster,
    OfficialLiquidForecaster,
    fit_scaler,
    generate_audit_trajectory,
)
from pilot_liquid_shift import derivative, regime_parameters, seed_everything
from run_controlled import SYSTEMS, sha
from run_real import write_json

FAMILIES = ("cfc", "gru")
TRAIN_Q = (0.50, 0.65, 0.80, 0.90, 1.00)
TEST_Q = (0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00)
SEEDS = tuple(range(6121, 6141))
WIDTH = 24
FIRST_SCORED = 5
SIGMA = 0.0015


def episodes(system, train, smoke):
    start, length = (934000000, 80) if train else (935000000, 120)
    start += SYSTEMS.index(system) * 100000
    return [generate_audit_trajectory(system, "none", "mild", start + i, length, length)
            for i in range(3 if smoke else 64)]


def features(episodes, scaler, reliabilities):
    base = np.stack([scaler.inputs(episode) for episode in episodes])
    target = np.stack([scaler.targets(episode) for episode in episodes])
    x, z, q_grid = [], [], []
    for q in reliabilities:
        for sign in (-1, 1):
            cue = np.full(base.shape[:-1] + (1,), sign, dtype=np.float32)
            reliability = np.full_like(cue, 2*q - 1)
            x.append(np.concatenate([base[..., :2], cue, reliability, base[..., 2:]], axis=-1))
            z.append(sign * target)
            q_grid.append(np.full((len(episodes), 1), q, dtype=np.float32))
    return [torch.from_numpy(np.concatenate(values)) for values in (x, z, q_grid)]


def clipped_normal_moments(mu):
    lo, hi = -3.0, 3.0
    left, right = (lo - mu) / SIGMA, (hi - mu) / SIGMA
    left_cdf, right_cdf = ndtr(left), ndtr(-right)
    mass = 1 - left_cdf - right_cdf
    left_pdf = np.exp(-left**2 / 2) / np.sqrt(2 * np.pi)
    right_pdf = np.exp(-right**2 / 2) / np.sqrt(2 * np.pi)
    first = left_pdf - right_pdf
    second = mass + left * left_pdf - right * right_pdf
    mean = lo * left_cdf + hi * right_cdf + mu * mass + SIGMA * first
    moment2 = lo**2 * left_cdf + hi**2 * right_cdf + mu**2 * mass + 2 * mu * SIGMA * first + SIGMA**2 * second
    return mean, np.maximum(0, moment2 - mean**2)


def physical_moments(system, base, scaler):
    pars = regime_parameters(system, "mild", False)
    mu = []
    for episode in base:
        mean = []
        for x, u, dt in zip(episode.x_in, episode.u, episode.dt):
            x, u, dt = float(x), float(u), float(dt)
            k1 = derivative(system, x, u, pars)
            k2 = derivative(system, x + dt * k1, u, pars)
            mean.append(x + 0.5 * dt * (k1 + k2))
        mu.append(mean)
    mean, variance = clipped_normal_moments(np.asarray(mu))
    return (mean - scaler.x_mean) / scaler.x_std, variance / scaler.x_std**2


def fit(model, examples, seed, steps):
    x, target, q = examples
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    rng = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        indices = torch.randint(len(x), (24,), generator=rng)
        pred, _ = model(x[indices])
        p, z, w = pred[:, FIRST_SCORED:], target[indices, FIRST_SCORED:], q[indices]
        loss = (w * (p - z)**2 + (1-w) * (p + z)**2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if not np.isfinite(float(loss.detach())):
        raise ValueError("Nonfinite cue loss")
    return float(loss.detach())


@torch.inference_mode()
def score(model, measures, base, mean, variance):
    x, labels, _ = measures
    model.eval()
    n = len(base)
    predict = np.concatenate([model(batch)[0].cpu().numpy() for batch in x.split(32)])
    predict = predict.reshape(len(TEST_Q), 2, n, -1).astype(float)[..., FIRST_SCORED:]
    z = labels.reshape(len(TEST_Q), 2, n, -1).numpy().astype(float)[..., FIRST_SCORED:]
    mean = mean[:, FIRST_SCORED:]
    var = variance[:, FIRST_SCORED:]
    bound = float((var + mean**2).mean())
    rows = []
    for k, q in enumerate(TEST_Q):
        floor = var + 4*q*(1-q)*mean**2
        conditional_prediction = (2*q-1) * np.stack([-mean, mean])
        gap = (predict[k] - conditional_prediction)**2
        empirical = q * (predict[k]-z[k])**2 + (1-q) * (predict[k]+z[k])**2
        for j, episode in enumerate(base):
            rows.append({"trajectory": episode.seed, "reliability": q, "at_training_q": q in TRAIN_Q,
                         "empirical_risk": float(empirical[:, j].mean()) / bound,
                         "conditional_risk": float((gap[:, j] + floor[j]).mean()) / bound,
                         "bayes_risk": float(floor[j].mean()) / bound,
                         "excess_risk": float(gap[:, j].mean()) / bound,
                         "base_risk": bound})
    return rows


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, test = episodes(args.system, True, args.smoke), episodes(args.system, False, args.smoke)
    assert set(episode.seed for episode in train).isdisjoint(episode.seed for episode in test)
    scaler = fit_scaler(train)
    moments = physical_moments(args.system, test, scaler)
    train_examples, test_examples = features(train, scaler, TRAIN_Q), features(test, scaler, TEST_Q)
    out = HERE / "results" / "cue" / ("smoke" if args.smoke else "formal") / args.system
    provenance = {"system": args.system, "train_q": list(TRAIN_Q), "test_q": list(TEST_Q),
                  "script_sha256": sha(Path(__file__)), "protocol_sha256": sha(HERE / "synthetic_protocol.md"),
                  "generator_sha256": sha(ROOT / "src/official_liquid_state_audit.py"),
                  "cpu_threads": 1, "numpy": np.__version__, "scipy": version("scipy"),
                  "torch": torch.__version__, "ncps": version("ncps"),
                  "train_ids": [t.seed for t in train], "test_ids": [t.seed for t in test]}
    stamp = out / "provenance.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != provenance:
        raise RuntimeError("Provenance mismatch in existing cue run directory")
    if not stamp.exists():
        write_json(stamp, provenance)
    for family in FAMILIES:
        for seed in SEEDS[:1] if args.smoke else SEEDS:
            report = out / family / f"{seed}.json"
            if report.exists():
                continue
            seed_everything(seed)
            model = (OfficialLiquidForecaster("cfc", WIDTH, scaler.dt_mean, feature_dim=4)
                     if family == "cfc" else DiscreteForecaster("gru", WIDTH, input_dim=5))
            start = time.perf_counter()
            loss = fit(model, train_examples, seed, 2 if args.smoke else 900)
            elapsed = time.perf_counter() - start
            rows = score(model, test_examples, test, *moments)
            if not all(row["conditional_risk"] + 1e-11 >= row["bayes_risk"] for row in rows):
                raise ValueError("Analytically integrated MSE violated conditional risk")
            ckpt = report.with_suffix(".pt")
            temporary = ckpt.with_suffix(".pt.tmp")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "family": family,
                        "width": WIDTH, "scaler": vars(scaler), "seed": seed}, temporary)
            temporary.replace(ckpt)
            write_json(report, {"system": args.system, "family": family, "seed": seed,
                                "params": sum(p.numel() for p in model.parameters()),
                                "training_seconds": elapsed, "training_loss": loss, "rows": rows,
                                "checkpoint_sha256": sha(ckpt)})
            print(f"cue {args.system} {family} seed={seed} training={elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("system", choices=SYSTEMS)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
