"""Falsifiable pilot for liquid-network adaptation under dynamics shift.

The experimental unit is a full trajectory.  Evaluation is prequential:
predict x[t+1], reveal x[t+1], then (optionally) update the model.  This file is
for the preregistered pilot in protocol/LIQUID_SHIFT_PROTOCOL.md, not for final
paper claims.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Trajectory:
    x: np.ndarray  # [steps + 1]
    u: np.ndarray  # [steps]
    dt: np.ndarray  # [steps]
    drift_step: int
    system: str
    strength: str
    seed: int


@dataclass
class Scaler:
    x_mean: float
    x_std: float
    u_mean: float
    u_std: float
    dt_mean: float
    dt_std: float

    def inputs(self, x: np.ndarray, u: np.ndarray, dt: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                (x - self.x_mean) / self.x_std,
                (u - self.u_mean) / self.u_std,
                dt / self.dt_mean,
            ],
            axis=-1,
        ).astype(np.float32)

    def targets(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.x_mean) / self.x_std).astype(np.float32)

    def inverse_targets(self, y: np.ndarray) -> np.ndarray:
        return y * self.x_std + self.x_mean


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def forcing_signal(rng: np.random.Generator, steps: int, dt: np.ndarray) -> np.ndarray:
    t = np.concatenate([[0.0], np.cumsum(dt)])[:-1]
    f1 = rng.uniform(0.25, 0.75)
    f2 = rng.uniform(0.8, 1.6)
    p1, p2 = rng.uniform(0, 2 * np.pi, size=2)
    u = np.sin(2 * np.pi * f1 * t + p1) + 0.45 * np.sin(2 * np.pi * f2 * t + p2)
    u += rng.normal(0.0, 0.06, size=steps)
    return u.astype(np.float32)


def regime_parameters(system: str, strength: str, post: bool) -> tuple[float, ...]:
    if system == "decay":
        if not post:
            return (0.45, 0.80)
        return (0.80 if strength == "mild" else 1.20, 0.80)
    if system == "cubic":
        if not post:
            return (0.35, 0.60, 0.55)
        return (0.35, 1.00 if strength == "mild" else 1.45, 0.55)
    raise ValueError(f"unknown system: {system}")


def derivative(system: str, x: float, u: float, pars: tuple[float, ...]) -> float:
    if system == "decay":
        a, gain = pars
        return -a * x + gain * math.tanh(u)
    growth, cubic, gain = pars
    return growth * x - cubic * (x**3) + gain * u


def generate_trajectory(
    system: str,
    strength: str,
    seed: int,
    steps: int,
    drift_step: int,
    with_drift: bool,
) -> Trajectory:
    rng = np.random.default_rng(seed)
    # A non-trivial one-step horizon prevents the last-observation baseline from
    # winning merely because adjacent samples are almost identical.
    dt = rng.uniform(0.12, 0.28, size=steps).astype(np.float32)
    u = forcing_signal(rng, steps, dt)
    x = np.zeros(steps + 1, dtype=np.float32)
    x[0] = rng.uniform(-0.65, 0.65)
    pre = regime_parameters(system, strength, False)
    post = regime_parameters(system, strength, True)
    for t in range(steps):
        pars = post if (with_drift and t >= drift_step) else pre
        # Heun integration reduces discretization artefacts that a network could exploit.
        k1 = derivative(system, float(x[t]), float(u[t]), pars)
        proposal = float(x[t]) + float(dt[t]) * k1
        k2 = derivative(system, proposal, float(u[t]), pars)
        x[t + 1] = x[t] + 0.5 * dt[t] * (k1 + k2)
        x[t + 1] += rng.normal(0.0, 0.0015)
        x[t + 1] = np.clip(x[t + 1], -3.0, 3.0)
    return Trajectory(x, u, dt, drift_step, system, strength, seed)


def fit_scaler(trajectories: list[Trajectory]) -> Scaler:
    xs = np.concatenate([tr.x[:-1] for tr in trajectories])
    us = np.concatenate([tr.u for tr in trajectories])
    dts = np.concatenate([tr.dt for tr in trajectories])

    def safe_std(a: np.ndarray) -> float:
        return max(float(np.std(a)), 1e-6)

    return Scaler(
        float(np.mean(xs)),
        safe_std(xs),
        float(np.mean(us)),
        safe_std(us),
        float(np.mean(dts)),
        safe_std(dts),
    )


def tensorize(trajectories: list[Trajectory], scaler: Scaler, device: torch.device):
    inp = np.stack([scaler.inputs(tr.x[:-1], tr.u, tr.dt) for tr in trajectories])
    target = np.stack([scaler.targets(tr.x[1:]) for tr in trajectories])
    return torch.from_numpy(inp).to(device), torch.from_numpy(target).to(device)


class LiquidCell(nn.Module):
    """A compact CfC-like cell with an explicit input-dependent decay gate."""

    def __init__(self, input_dim: int, hidden_dim: int, dt_reference: float):
        super().__init__()
        joint = input_dim + hidden_dim
        self.hidden_dim = hidden_dim
        self.dt_reference = float(dt_reference)
        self.candidate_net = nn.Sequential(
            nn.Linear(joint, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.rate_net = nn.Linear(joint, hidden_dim)

    def forward(self, inp: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        joint = torch.cat([inp, h], dim=-1)
        candidate = torch.tanh(self.candidate_net(joint))
        rate = F.softplus(self.rate_net(joint)) + 0.05
        # The third input is dt divided by its training-set mean, so the liquid
        # gate receives the actual elapsed time without test-set statistics.
        dt_factor = torch.clamp(inp[..., 2:3] * self.dt_reference, 0.02, 0.50)
        retention = torch.exp(-rate * dt_factor)
        return retention * h + (1.0 - retention) * candidate


class LiquidForecaster(nn.Module):
    def __init__(self, hidden_dim: int, dt_reference: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = LiquidCell(3, hidden_dim, dt_reference)
        self.head = nn.Linear(hidden_dim, 1)

    def step(self, inp: torch.Tensor, h: torch.Tensor | None = None):
        if h is None:
            h = torch.zeros(inp.shape[0], self.hidden_dim, device=inp.device)
        h = self.cell(inp, h)
        return self.head(h).squeeze(-1), h

    def forward(self, seq: torch.Tensor):
        h = None
        out = []
        for t in range(seq.shape[1]):
            y, h = self.step(seq[:, t], h)
            out.append(y)
        return torch.stack(out, dim=1)


class GRUForecaster(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = nn.GRUCell(3, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def step(self, inp: torch.Tensor, h: torch.Tensor | None = None):
        if h is None:
            h = torch.zeros(inp.shape[0], self.hidden_dim, device=inp.device)
        h = self.cell(inp, h)
        return self.head(h).squeeze(-1), h

    def forward(self, seq: torch.Tensor):
        h = None
        out = []
        for t in range(seq.shape[1]):
            y, h = self.step(seq[:, t], h)
            out.append(y)
        return torch.stack(out, dim=1)


def train_model(
    model: nn.Module,
    inp: torch.Tensor,
    target: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> list[float]:
    generator = torch.Generator(device=inp.device)
    generator.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    history: list[float] = []
    model.train()
    for step in range(steps):
        idx = torch.randint(0, inp.shape[0], (min(batch_size, inp.shape[0]),), generator=generator, device=inp.device)
        pred = model(inp[idx])
        loss = F.mse_loss(pred[:, 5:], target[idx, 5:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            history.append(float(loss.detach().cpu()))
    return history


def parameter_count(parameters: Iterable[torch.nn.Parameter]) -> int:
    return sum(p.numel() for p in parameters)


def adaptation_parameters(model: nn.Module, family: str, mode: str):
    if mode == "frozen":
        return []
    if mode == "head":
        return list(model.head.parameters())
    if family == "liquid" and mode == "gate":
        return list(model.cell.rate_net.parameters())
    if mode == "full":
        return list(model.parameters())
    if mode == "matched":
        # Masks are constructed separately; expose non-head recurrent parameters.
        return [p for n, p in model.named_parameters() if not n.startswith("head.")]
    raise ValueError((family, mode))


def matched_gradient_masks(
    model: nn.Module, family: str, target_count: int, seed: int
) -> dict[str, torch.Tensor]:
    eligible = [(n, p) for n, p in model.named_parameters() if not n.startswith("head.")]
    total = sum(p.numel() for _, p in eligible)
    count = min(target_count, total)
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(total, size=count, replace=False).tolist())
    masks: dict[str, torch.Tensor] = {}
    offset = 0
    for name, p in eligible:
        flat = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        local = [i - offset for i in chosen if offset <= i < offset + p.numel()]
        if local:
            flat[torch.tensor(local, device=p.device)] = True
        masks[name] = flat.reshape_as(p)
        offset += p.numel()
    return masks


def apply_gradient_masks(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    for name, p in model.named_parameters():
        if p.grad is not None:
            mask = masks.get(name)
            if mask is None:
                p.grad.zero_()
            else:
                p.grad.mul_(mask)


def sequence_mse(model: nn.Module, trajectories: list[Trajectory], scaler: Scaler, device: torch.device) -> float:
    inp, target = tensorize(trajectories, scaler, device)
    model.eval()
    with torch.no_grad():
        pred = model(inp)
        return float(F.mse_loss(pred[:, 5:], target[:, 5:]).cpu())


def recovery_steps(errors: np.ndarray, pre_level: float, window: int = 12) -> float:
    threshold = max(2.0 * pre_level, 0.02)
    if len(errors) < window:
        return float("nan")
    rolling = np.convolve(errors, np.ones(window) / window, mode="valid")
    hit = np.flatnonzero(rolling <= threshold)
    return float(hit[0] + window) if len(hit) else float("nan")


def evaluate_online(
    pretrained: nn.Module,
    family: str,
    mode: str,
    trajectory: Trajectory,
    retention_set: list[Trajectory],
    scaler: Scaler,
    device: torch.device,
    adaptation_lr: float,
    adapt_every: int,
    buffer_size: int,
    matched_count: int,
    mask_seed: int,
) -> dict:
    model = copy.deepcopy(pretrained).to(device)
    model.eval()
    before_retention = sequence_mse(pretrained, retention_set, scaler, device)
    params = adaptation_parameters(model, family, mode)
    masks: dict[str, torch.Tensor] = {}
    if mode == "matched":
        masks = matched_gradient_masks(model, family, matched_count, mask_seed)
    opt = torch.optim.Adam(params, lr=adaptation_lr) if params else None

    inp_np = scaler.inputs(trajectory.x[:-1], trajectory.u, trajectory.dt)
    target_np = scaler.targets(trajectory.x[1:])
    inp_all = torch.from_numpy(inp_np).to(device)
    target_all = torch.from_numpy(target_np).to(device)
    h = None
    errors: list[float] = []
    predictions: list[float] = []
    adapt_seconds = 0.0

    for t in range(len(trajectory.u)):
        model.eval()
        with torch.no_grad():
            pred_std, h = model.step(inp_all[t : t + 1], h)
            pred_raw = float(pred_std.item() * scaler.x_std + scaler.x_mean)
        target_raw = float(trajectory.x[t + 1])
        predictions.append(pred_raw)
        errors.append(((pred_raw - target_raw) / scaler.x_std) ** 2)

        revealed = t + 1
        if (
            opt is not None
            and t >= trajectory.drift_step
            and revealed % adapt_every == 0
        ):
            start = max(0, revealed - buffer_size)
            seq = inp_all[start:revealed].unsqueeze(0)
            target = target_all[start:revealed].unsqueeze(0)
            tic = time.perf_counter()
            model.train()
            pred = model(seq)
            loss = F.mse_loss(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if masks:
                apply_gradient_masks(model, masks)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            adapt_seconds += time.perf_counter() - tic
            h = h.detach() if h is not None else None

    err = np.asarray(errors, dtype=np.float64)
    d = trajectory.drift_step
    pre = err[max(0, d - 30) : d]
    post = err[d:]
    early = post[: min(30, len(post))]
    late = post[-min(30, len(post)) :]
    after_retention = sequence_mse(model, retention_set, scaler, device)
    trainable = parameter_count(params)
    if mode == "matched":
        trainable = sum(int(m.sum().item()) for m in masks.values())
    return {
        "family": family,
        "mode": mode,
        "trajectory_seed": trajectory.seed,
        "system": trajectory.system,
        "strength": trajectory.strength,
        "pre_nmse": float(np.mean(pre)),
        "post_nmse": float(np.mean(post)),
        "early_post_nmse": float(np.mean(early)),
        "late_post_nmse": float(np.mean(late)),
        "recovery_steps": recovery_steps(post, float(np.mean(pre))),
        "retention_ratio": float(after_retention / max(before_retention, 1e-12)),
        "retention_before_nmse": before_retention,
        "retention_after_nmse": after_retention,
        "adapt_seconds": adapt_seconds,
        "trainable_parameters": trainable,
        "predictions": predictions,
    }


def naive_row(trajectory: Trajectory, scaler: Scaler) -> dict:
    pred = trajectory.x[:-1]
    target = trajectory.x[1:]
    err = ((pred - target) / scaler.x_std) ** 2
    d = trajectory.drift_step
    pre = err[max(0, d - 30) : d]
    post = err[d:]
    return {
        "family": "naive",
        "mode": "last_value",
        "trajectory_seed": trajectory.seed,
        "system": trajectory.system,
        "strength": trajectory.strength,
        "pre_nmse": float(np.mean(pre)),
        "post_nmse": float(np.mean(post)),
        "early_post_nmse": float(np.mean(post[: min(30, len(post))])),
        "late_post_nmse": float(np.mean(post[-min(30, len(post)) :])),
        "recovery_steps": recovery_steps(post, float(np.mean(pre))),
        "retention_ratio": 1.0,
        "retention_before_nmse": float("nan"),
        "retention_after_nmse": float("nan"),
        "adapt_seconds": 0.0,
        "trainable_parameters": 0,
        "predictions": pred.astype(float).tolist(),
    }


def bootstrap_ci(values: np.ndarray, seed: int, n_boot: int = 2000) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = np.mean(rng.choice(values, size=len(values), replace=True))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["system"], row["strength"], row["family"], row["mode"])
        groups.setdefault(key, []).append(row)
    output = []
    metrics = ["pre_nmse", "post_nmse", "early_post_nmse", "late_post_nmse", "retention_ratio", "adapt_seconds"]
    for key, items in sorted(groups.items()):
        record = dict(zip(["system", "strength", "family", "mode"], key))
        record["n_trajectories"] = len(items)
        record["trainable_parameters"] = items[0]["trainable_parameters"]
        for metric in metrics:
            values = np.asarray([r[metric] for r in items], dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                lo, hi = bootstrap_ci(values, abs(hash((key, metric))) % (2**32))
                record[f"{metric}_mean"] = float(np.mean(values))
                record[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                record[f"{metric}_ci_low"] = lo
                record[f"{metric}_ci_high"] = hi
        output.append(record)
    return output


def paired_contrasts(rows: list[dict]) -> list[dict]:
    index = {
        (r["system"], r["strength"], r["trajectory_seed"], r["family"], r["mode"]): r
        for r in rows
    }
    contrasts = [
        (("liquid", "gate"), ("liquid", "head")),
        (("liquid", "gate"), ("liquid", "full")),
        (("liquid", "gate"), ("liquid", "matched")),
        (("liquid", "gate"), ("gru", "matched")),
    ]
    output = []
    cells = sorted({(r["system"], r["strength"]) for r in rows})
    seeds = sorted({r["trajectory_seed"] for r in rows})
    for system, strength in cells:
        for left, right in contrasts:
            diffs = []
            for seed in seeds:
                l = index.get((system, strength, seed, *left))
                r = index.get((system, strength, seed, *right))
                if l is not None and r is not None:
                    diffs.append(l["post_nmse"] - r["post_nmse"])
            if diffs:
                arr = np.asarray(diffs)
                lo, hi = bootstrap_ci(arr, abs(hash((system, strength, left, right))) % (2**32))
                output.append(
                    {
                        "system": system,
                        "strength": strength,
                        "left": f"{left[0]}:{left[1]}",
                        "right": f"{right[0]}:{right[1]}",
                        "metric": "post_nmse",
                        "mean_paired_difference_left_minus_right": float(np.mean(arr)),
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_trajectories": len(arr),
                        "fraction_left_better": float(np.mean(arr < 0)),
                    }
                )
    return output


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fields = sorted({k for r in records for k in r.keys() if k != "predictions"})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({k: v for k, v in record.items() if k != "predictions"})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--systems", default="decay,cubic")
    p.add_argument("--strengths", default="mild,strong")
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--drift-step", type=int, default=90)
    p.add_argument("--train-sequences", type=int, default=96)
    p.add_argument("--retention-sequences", type=int, default=8)
    p.add_argument("--test-trajectories", type=int, default=8)
    p.add_argument("--train-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--hidden-dim", type=int, default=24)
    p.add_argument("--pretrain-lr", type=float, default=2e-3)
    p.add_argument("--adapt-lr", type=float, default=2e-3)
    p.add_argument("--adapt-every", type=int, default=4)
    p.add_argument("--buffer-size", type=int, default=24)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default="results/liquid_shift_pilot_v001")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    strengths = [s.strip() for s in args.strengths.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    training_records: list[dict] = []
    run_start = time.perf_counter()

    for system in systems:
        for train_seed in seeds:
            seed_everything(train_seed)
            train = [
                generate_trajectory(system, "mild", train_seed * 100_000 + i, args.drift_step, args.drift_step, False)
                for i in range(args.train_sequences)
            ]
            retention = [
                generate_trajectory(system, "mild", train_seed * 100_000 + 50_000 + i, args.drift_step, args.drift_step, False)
                for i in range(args.retention_sequences)
            ]
            scaler = fit_scaler(train)
            inp, target = tensorize(train, scaler, device)
            models = {
                "liquid": LiquidForecaster(args.hidden_dim, scaler.dt_mean).to(device),
                "gru": GRUForecaster(args.hidden_dim).to(device),
            }
            for family, model in models.items():
                tic = time.perf_counter()
                history = train_model(
                    model, inp, target, args.train_steps, args.batch_size, args.pretrain_lr, train_seed
                )
                training_records.append(
                    {
                        "system": system,
                        "train_seed": train_seed,
                        "family": family,
                        "parameters": parameter_count(model.parameters()),
                        "final_train_loss": history[-1],
                        "retention_nmse": sequence_mse(model, retention, scaler, device),
                        "training_seconds": time.perf_counter() - tic,
                        "loss_history": history,
                    }
                )

            gate_count = parameter_count(models["liquid"].cell.rate_net.parameters())
            for strength in strengths:
                tests = [
                    generate_trajectory(
                        system,
                        strength,
                        900_000_000 + train_seed * 10_000 + i,
                        args.steps,
                        args.drift_step,
                        True,
                    )
                    for i in range(args.test_trajectories)
                ]
                for tr in tests:
                    all_rows.append(naive_row(tr, scaler))
                    for family, model in models.items():
                        modes = ["frozen", "head", "matched", "full"]
                        if family == "liquid":
                            modes.insert(2, "gate")
                        for mode in modes:
                            lr = args.adapt_lr * (0.25 if mode == "full" else 1.0)
                            row = evaluate_online(
                                model,
                                family,
                                mode,
                                tr,
                                retention,
                                scaler,
                                device,
                                lr,
                                args.adapt_every,
                                args.buffer_size,
                                gate_count,
                                mask_seed=train_seed * 1000 + tr.seed % 1000,
                            )
                            row["train_seed"] = train_seed
                            all_rows.append(row)

    summaries = summarize(all_rows)
    contrasts = paired_contrasts(all_rows)
    write_csv(outdir / "trajectory_metrics.csv", all_rows)
    write_csv(outdir / "summary_metrics.csv", summaries)
    write_csv(outdir / "paired_contrasts.csv", contrasts)
    write_csv(outdir / "training_metrics.csv", training_records)
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "preregistered liquid-shift pilot; not final manuscript evidence",
        "arguments": vars(args),
        "device": str(device),
        "torch_version": torch.__version__,
        "elapsed_seconds": time.perf_counter() - run_start,
        "n_trajectory_rows": len(all_rows),
        "n_summary_rows": len(summaries),
        "training": training_records,
        "summaries": summaries,
        "paired_contrasts": contrasts,
    }
    with (outdir / "pilot_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=True)
    print(json.dumps({k: report[k] for k in ["elapsed_seconds", "n_trajectory_rows", "n_summary_rows"]}, indent=2))


if __name__ == "__main__":
    main()
