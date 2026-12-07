"""Official LTC/CfC falsification matrix for state versus concept adaptation.

This script uses the author-maintained ``ncps`` package.  It evaluates fixed
weights under controlled shift classes and separates state carry from state
reset.  It deliberately performs no online gradient update.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ncps.torch import CfC, LTC
from torch import nn
from torch.nn import functional as F

from pilot_liquid_shift import derivative, regime_parameters, seed_everything


@dataclass
class AuditTrajectory:
    x_in: np.ndarray
    u: np.ndarray
    dt: np.ndarray
    y: np.ndarray
    drift_step: int
    system: str
    shift: str
    strength: str
    seed: int


@dataclass
class AuditScaler:
    x_mean: float
    x_std: float
    u_mean: float
    u_std: float
    dt_mean: float

    def inputs(self, tr: AuditTrajectory) -> np.ndarray:
        return np.stack(
            [
                (tr.x_in - self.x_mean) / self.x_std,
                (tr.u - self.u_mean) / self.u_std,
                tr.dt / self.dt_mean,
            ],
            axis=-1,
        ).astype(np.float32)

    def targets(self, tr: AuditTrajectory) -> np.ndarray:
        return ((tr.y - self.x_mean) / self.x_std).astype(np.float32)


def make_forcing(rng: np.random.Generator, dt: np.ndarray) -> np.ndarray:
    t = np.concatenate([[0.0], np.cumsum(dt)])[:-1]
    f1, f2 = rng.uniform(0.08, 0.35), rng.uniform(0.35, 0.90)
    p1, p2 = rng.uniform(0, 2 * np.pi, size=2)
    u = np.sin(2 * np.pi * f1 * t + p1) + 0.4 * np.sin(2 * np.pi * f2 * t + p2)
    u += rng.normal(0, 0.04, size=len(dt))
    return u.astype(np.float32)


def generate_audit_trajectory(
    system: str,
    shift: str,
    strength: str,
    seed: int,
    steps: int,
    drift_step: int,
) -> AuditTrajectory:
    rng = np.random.default_rng(seed)
    dt = rng.uniform(0.12, 0.28, size=steps).astype(np.float32)
    if shift == "timewarp":
        high = (0.28, 0.40) if strength == "mild" else (0.38, 0.55)
        dt[drift_step:] = rng.uniform(*high, size=steps - drift_step)
    u = make_forcing(rng, dt)
    latent = np.zeros(steps + 1, dtype=np.float32)
    latent[0] = rng.uniform(-0.6, 0.6)
    pre = regime_parameters(system, strength, False)
    post = regime_parameters(system, strength, True)
    for t in range(steps):
        pars = post if shift == "dynamics" and t >= drift_step else pre
        k1 = derivative(system, float(latent[t]), float(u[t]), pars)
        proposal = float(latent[t]) + float(dt[t]) * k1
        k2 = derivative(system, proposal, float(u[t]), pars)
        latent[t + 1] = latent[t] + 0.5 * dt[t] * (k1 + k2) + rng.normal(0, 0.0015)
        latent[t + 1] = np.clip(latent[t + 1], -3.0, 3.0)

    x_in = latent[:-1].copy()
    y = latent[1:].copy()
    if shift == "observation":
        noise = 0.06 if strength == "mild" else 0.14
        bias = 0.10 if strength == "mild" else 0.25
        x_in[drift_step:] += bias + rng.normal(0, noise, size=steps - drift_step)
    elif shift == "conflict":
        # The target mechanism changes without a cue in x/u/dt.  Previous labels
        # are not model inputs, so fixed models cannot infer the sign convention.
        factor = -0.5 if strength == "mild" else -1.0
        y[drift_step:] = factor * latent[drift_step + 1 :]
    elif shift not in {"none", "timewarp", "dynamics"}:
        raise ValueError(shift)
    return AuditTrajectory(x_in, u, dt, y, drift_step, system, shift, strength, seed)


def fit_scaler(data: list[AuditTrajectory]) -> AuditScaler:
    xs = np.concatenate([d.x_in for d in data])
    us = np.concatenate([d.u for d in data])
    dts = np.concatenate([d.dt for d in data])
    return AuditScaler(
        float(xs.mean()), max(float(xs.std()), 1e-6),
        float(us.mean()), max(float(us.std()), 1e-6),
        float(dts.mean()),
    )


def tensorize(data: list[AuditTrajectory], scaler: AuditScaler, device: torch.device):
    x = torch.from_numpy(np.stack([scaler.inputs(d) for d in data])).to(device)
    y = torch.from_numpy(np.stack([scaler.targets(d) for d in data])).to(device)
    return x, y


class OfficialLiquidForecaster(nn.Module):
    def __init__(self, kind: str, hidden: int, dt_reference: float, gap_blind: bool = False, feature_dim: int = 2):
        super().__init__()
        self.kind = kind
        self.hidden = hidden
        self.dt_reference = float(dt_reference)
        self.gap_blind = gap_blind
        self.feature_dim = int(feature_dim)
        if kind == "cfc":
            # ncps defaults to a 128-unit backbone, which makes a nominally
            # 16-unit CfC roughly ten times larger than matched GRU/LTC models.
            # Use the recurrent width as backbone width for a defensible budget.
            self.rnn = CfC(
                self.feature_dim,
                hidden,
                return_sequences=True,
                batch_first=True,
                backbone_units=hidden,
                backbone_layers=1,
                backbone_dropout=0,
            )
        elif kind == "ltc":
            self.rnn = LTC(self.feature_dim, hidden, return_sequences=True, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, 1)

    def forward(self, seq: torch.Tensor, hx=None):
        features = seq[..., : self.feature_dim]
        if self.gap_blind:
            times = None
        else:
            # ncps 1.0.1 squeezes the per-step timespan before passing it to
            # the cell. Expanding across units preserves [batch, units] and
            # avoids the documented scalar-timespan path collapsing to [batch].
            base_dt = (seq[..., -1] * self.dt_reference).unsqueeze(-1)
            times = base_dt.expand(*base_dt.shape[:-1], self.hidden)
        out, hx = self.rnn(features, hx=hx, timespans=times)
        return self.head(out).squeeze(-1), hx

    def step(self, inp: torch.Tensor, hx=None):
        pred, hx = self.forward(inp.unsqueeze(1), hx=hx)
        return pred[:, 0], hx


class DiscreteForecaster(nn.Module):
    def __init__(self, kind: str, hidden: int, input_dim: int = 3):
        super().__init__()
        self.kind = kind
        self.hidden = hidden
        if kind == "gru":
            self.rnn = nn.GRU(input_dim, hidden, batch_first=True)
        elif kind == "lstm":
            self.rnn = nn.LSTM(input_dim, hidden, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, 1)

    def forward(self, seq: torch.Tensor, hx=None):
        out, hx = self.rnn(seq, hx)
        return self.head(out).squeeze(-1), hx

    def step(self, inp: torch.Tensor, hx=None):
        pred, hx = self.forward(inp.unsqueeze(1), hx=hx)
        return pred[:, 0], hx


def train_model(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int,
    batch: int,
    lr: float,
    seed: int,
    weight_decay: float = 1e-5,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    history = []
    model.train()
    for step in range(steps):
        idx = torch.randint(0, x.shape[0], (min(batch, x.shape[0]),), generator=gen, device=x.device)
        pred, _ = model(x[idx])
        loss = F.mse_loss(pred[:, 5:], y[idx, 5:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            history.append(float(loss.detach().cpu()))
    return history


def evaluate(model: nn.Module, tr: AuditTrajectory, scaler: AuditScaler, device: torch.device, state_mode: str):
    inp = torch.from_numpy(scaler.inputs(tr)).to(device)
    target = tr.y
    preds = []
    hx = None
    model.eval()
    with torch.no_grad():
        for t in range(len(tr.y)):
            if state_mode == "reset":
                hx = None
            pred, hx = model.step(inp[t : t + 1], hx)
            preds.append(float(pred.item() * scaler.x_std + scaler.x_mean))
    preds = np.asarray(preds)
    err = ((preds - target) / scaler.x_std) ** 2
    d = tr.drift_step
    return {
        "pre_nmse": float(err[max(0, d - 30):d].mean()),
        "post_nmse": float(err[d:].mean()),
        "early_post_nmse": float(err[d:min(len(err), d + 30)].mean()),
        "late_post_nmse": float(err[max(d, len(err) - 30):].mean()),
    }


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, mean, mean
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    return mean, mean - 1.96 * se, mean + 1.96 * se


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", default="decay,cubic")
    p.add_argument("--shifts", default="timewarp,observation,dynamics,conflict")
    p.add_argument("--strengths", default="mild,strong")
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--steps", type=int, default=140)
    p.add_argument("--drift-step", type=int, default=70)
    p.add_argument("--train-sequences", type=int, default=48)
    p.add_argument("--test-trajectories", type=int, default=6)
    p.add_argument("--train-steps", type=int, default=350)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--hidden", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default="results/official_liquid_state_audit_v001")
    return p.parse_args()


def main():
    args = parse_args()
    systems = args.systems.split(",")
    shifts = args.shifts.split(",")
    strengths = args.strengths.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    device = torch.device(args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows, training = [], []
    started = time.perf_counter()

    for system in systems:
        for train_seed in seeds:
            seed_everything(train_seed)
            train = [
                generate_audit_trajectory(system, "none", "mild", train_seed * 100_000 + i, args.drift_step, args.drift_step)
                for i in range(args.train_sequences)
            ]
            scaler = fit_scaler(train)
            x, y = tensorize(train, scaler, device)
            models = {
                "cfc_dt": OfficialLiquidForecaster("cfc", args.hidden, scaler.dt_mean, False).to(device),
                "cfc_gapblind": OfficialLiquidForecaster("cfc", args.hidden, scaler.dt_mean, True).to(device),
                "ltc_dt": OfficialLiquidForecaster("ltc", args.hidden, scaler.dt_mean, False).to(device),
                "gru_dt": DiscreteForecaster("gru", args.hidden).to(device),
                "lstm_dt": DiscreteForecaster("lstm", args.hidden).to(device),
            }
            for name, model in models.items():
                tic = time.perf_counter()
                history = train_model(model, x, y, args.train_steps, args.batch_size, args.lr, train_seed)
                training.append({
                    "system": system, "train_seed": train_seed, "model": name,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "final_train_loss": history[-1], "training_seconds": time.perf_counter() - tic,
                })
            for shift in shifts:
                for strength in strengths:
                    tests = [
                        generate_audit_trajectory(system, shift, strength,
                                                  700_000_000 + train_seed * 10_000 + i,
                                                  args.steps, args.drift_step)
                        for i in range(args.test_trajectories)
                    ]
                    for tr in tests:
                        naive = ((tr.x_in - tr.y) / scaler.x_std) ** 2
                        rows.append({
                            "system": system, "shift": shift, "strength": strength,
                            "train_seed": train_seed, "trajectory_seed": tr.seed,
                            "model": "last_value", "state_mode": "na",
                            "pre_nmse": float(naive[max(0, tr.drift_step - 30):tr.drift_step].mean()),
                            "post_nmse": float(naive[tr.drift_step:].mean()),
                            "early_post_nmse": float(naive[tr.drift_step:tr.drift_step + 30].mean()),
                            "late_post_nmse": float(naive[-30:].mean()),
                        })
                        for name, model in models.items():
                            for state_mode in ["carry", "reset"]:
                                metric = evaluate(model, tr, scaler, device, state_mode)
                                rows.append({
                                    "system": system, "shift": shift, "strength": strength,
                                    "train_seed": train_seed, "trajectory_seed": tr.seed,
                                    "model": name, "state_mode": state_mode, **metric,
                                })

    # Inference summaries use the training seed as model-level unit.
    seed_groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["system"], r["shift"], r["strength"], r["model"], r["state_mode"], r["train_seed"])
        seed_groups.setdefault(key, []).append(r)
    seed_rows = []
    for key, items in seed_groups.items():
        rec = dict(zip(["system", "shift", "strength", "model", "state_mode", "train_seed"], key))
        for metric in ["pre_nmse", "post_nmse", "early_post_nmse", "late_post_nmse"]:
            rec[metric] = float(np.mean([x[metric] for x in items]))
        seed_rows.append(rec)
    summary_groups: dict[tuple, list[dict]] = {}
    for r in seed_rows:
        key = (r["system"], r["shift"], r["strength"], r["model"], r["state_mode"])
        summary_groups.setdefault(key, []).append(r)
    summaries = []
    for key, items in sorted(summary_groups.items()):
        rec = dict(zip(["system", "shift", "strength", "model", "state_mode"], key))
        rec["n_train_seeds"] = len(items)
        for metric in ["pre_nmse", "post_nmse", "early_post_nmse", "late_post_nmse"]:
            mean, lo, hi = mean_ci([x[metric] for x in items])
            rec[f"{metric}_mean"] = mean
            rec[f"{metric}_ci_low"] = lo
            rec[f"{metric}_ci_high"] = hi
        summaries.append(rec)

    write_csv(out / "trajectory_metrics.csv", rows)
    write_csv(out / "seed_metrics.csv", seed_rows)
    write_csv(out / "summary_metrics.csv", summaries)
    write_csv(out / "training_metrics.csv", training)
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arguments": vars(args), "device": str(device), "torch": torch.__version__,
        "ncps_distribution_version": "1.0.1", "elapsed_seconds": time.perf_counter() - started,
        "n_rows": len(rows), "n_seed_rows": len(seed_rows), "summaries": summaries,
    }
    with (out / "audit_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({"elapsed_seconds": report["elapsed_seconds"], "n_rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
