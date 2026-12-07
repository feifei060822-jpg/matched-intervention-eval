"""Frozen-config confirmatory test for controlled liquid-state shifts."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from official_liquid_state_audit import (
    DiscreteForecaster,
    OfficialLiquidForecaster,
    fit_scaler,
    generate_audit_trajectory,
    tensorize,
    train_model,
    write_csv,
)
from pilot_liquid_shift import seed_everything


SYSTEMS = ("decay", "cubic")
SHIFTS = ("timewarp", "observation", "dynamics", "conflict")
STRENGTHS = ("mild", "strong")
MODELS = ("cfc_dt", "cfc_gapblind", "ltc_dt", "gru_dt", "lstm_dt")
TEST_SEEDS = (101, 211, 307, 401, 503, 601, 701, 809, 907, 1009)
FAMILY = {
    "cfc_dt": "cfc",
    "cfc_gapblind": "cfc",
    "ltc_dt": "ltc",
    "gru_dt": "gru",
    "lstm_dt": "lstm",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seeds", default=",".join(map(str, TEST_SEEDS)))
    parser.add_argument("--test-trajectories", type=int, default=16)
    parser.add_argument("--train-sequences", type=int, default=48)
    parser.add_argument("--sequence-steps", type=int, default=140)
    parser.add_argument("--drift-step", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--override-update-count", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--configurations",
        default="results/formal_controlled_hpo_v001/selected_configurations_frozen_20260723.json",
    )
    parser.add_argument("--output", default="results/formal_controlled_test_v001")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_rows(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    return pd.read_csv(path).to_dict("records")


def make_model(name: str, hidden: int, dt_reference: float):
    if name == "cfc_dt":
        return OfficialLiquidForecaster("cfc", hidden, dt_reference, gap_blind=False)
    if name == "cfc_gapblind":
        return OfficialLiquidForecaster("cfc", hidden, dt_reference, gap_blind=True)
    if name == "ltc_dt":
        return OfficialLiquidForecaster("ltc", hidden, dt_reference, gap_blind=False)
    if name in {"gru_dt", "lstm_dt"}:
        return DiscreteForecaster(name.removesuffix("_dt"), hidden)
    raise ValueError(name)


def batch_metrics(model, trajectories: list, scaler, device: torch.device, state_mode: str):
    inputs = torch.from_numpy(
        np.stack([scaler.inputs(trajectory) for trajectory in trajectories])
    ).to(device)
    model.eval()
    tic = time.perf_counter()
    with torch.no_grad():
        if state_mode == "carry":
            prediction, _ = model(inputs)
        elif state_mode == "reset":
            n, steps, features = inputs.shape
            flat = inputs.reshape(n * steps, 1, features)
            prediction, _ = model(flat)
            prediction = prediction[:, 0].reshape(n, steps)
        else:
            raise ValueError(state_mode)
    inference_seconds = time.perf_counter() - tic
    prediction = prediction.detach().cpu().numpy() * scaler.x_std + scaler.x_mean
    rows = []
    for values, trajectory in zip(prediction, trajectories):
        error = ((values - trajectory.y) / scaler.x_std) ** 2
        drift = trajectory.drift_step
        rows.append(
            {
                "pre_nmse": float(error[max(0, drift - 30):drift].mean()),
                "post_nmse": float(error[drift:].mean()),
                "early_post_nmse": float(error[drift:min(len(error), drift + 30)].mean()),
                "late_post_nmse": float(error[max(drift, len(error) - 30):].mean()),
                "inference_seconds_per_trajectory": inference_seconds / len(trajectories),
            }
        )
    return rows


def baseline_metrics(trajectory, scaler) -> dict[str, float]:
    error = ((trajectory.x_in - trajectory.y) / scaler.x_std) ** 2
    drift = trajectory.drift_step
    return {
        "pre_nmse": float(error[max(0, drift - 30):drift].mean()),
        "post_nmse": float(error[drift:].mean()),
        "early_post_nmse": float(error[drift:min(len(error), drift + 30)].mean()),
        "late_post_nmse": float(error[max(drift, len(error) - 30):].mean()),
        "inference_seconds_per_trajectory": 0.0,
    }


def metric_key(row: dict) -> tuple:
    return (
        row["system"], row["model"], int(row["train_seed"]), row["shift"],
        row["strength"], int(row["trajectory_seed"]), row["state_mode"],
    )


def drop_fit(rows: list[dict], system: str, model: str, seed: int) -> list[dict]:
    return [
        row for row in rows
        if not (
            row["system"] == system
            and row["model"] == model
            and int(row["train_seed"]) == seed
        )
    ]


def fit_complete(rows: list[dict], system: str, model: str, seed: int, expected: int) -> bool:
    keys = {
        metric_key(row) for row in rows
        if row["system"] == system
        and row["model"] == model
        and int(row["train_seed"]) == seed
    }
    return len(keys) == expected


def test_trajectories(system: str, system_index: int, steps: int, drift: int, count: int):
    cells = {}
    for shift_index, shift in enumerate(SHIFTS):
        for strength_index, strength in enumerate(STRENGTHS):
            cells[(shift, strength)] = [
                generate_audit_trajectory(
                    system,
                    shift,
                    strength,
                    900_000_000 + system_index * 1_000_000
                    + shift_index * 10_000 + strength_index * 1_000 + index,
                    steps,
                    drift,
                )
                for index in range(count)
            ]
    return cells


def main() -> None:
    args = parse_args()
    systems = [item.strip() for item in args.systems.split(",") if item.strip()]
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if set(systems) - set(SYSTEMS) or set(models) - set(MODELS):
        raise ValueError("Unknown system or model requested.")
    config_path = Path(args.configurations).resolve()
    frozen = json.loads(config_path.read_text(encoding="utf-8"))
    if not frozen.get("full_protocol_complete", False):
        raise RuntimeError("Controlled HPO manifest is not complete.")
    config_hash = sha256(config_path)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metric_path = output / "trajectory_metrics.csv"
    training_path = output / "training_metrics.csv"
    metric_rows = load_rows(metric_path)
    training_rows = load_rows(training_path)
    device = torch.device(args.device)
    started = time.perf_counter()

    for system_index, system in enumerate(SYSTEMS):
        if system not in systems:
            continue
        tests = test_trajectories(
            system, system_index, args.sequence_steps, args.drift_step,
            args.test_trajectories,
        )
        for seed in seeds:
            training_data = [
                generate_audit_trajectory(
                    system, "none", "mild",
                    800_000_000 + system_index * 10_000_000 + seed * 1_000 + index,
                    args.drift_step, args.drift_step,
                )
                for index in range(args.train_sequences)
            ]
            scaler = fit_scaler(training_data)
            x_train, y_train = tensorize(training_data, scaler, device)

            baseline_expected = len(SHIFTS) * len(STRENGTHS) * args.test_trajectories
            if not fit_complete(metric_rows, system, "last_value", seed, baseline_expected):
                metric_rows = drop_fit(metric_rows, system, "last_value", seed)
                for (shift, strength), trajectories in tests.items():
                    for trajectory in trajectories:
                        metric_rows.append(
                            {
                                "system": system,
                                "model": "last_value",
                                "train_seed": seed,
                                "shift": shift,
                                "strength": strength,
                                "trajectory_seed": trajectory.seed,
                                "state_mode": "na",
                                **baseline_metrics(trajectory, scaler),
                            }
                        )
                write_csv(metric_path, metric_rows)

            for name in models:
                expected = baseline_expected * 2
                if fit_complete(metric_rows, system, name, seed, expected):
                    continue
                metric_rows = drop_fit(metric_rows, system, name, seed)
                training_rows = drop_fit(training_rows, system, name, seed)
                config = frozen["selected"][system][FAMILY[name]]
                seed_everything(seed)
                model = make_model(name, int(config["hidden_width"]), scaler.dt_mean).to(device)
                parameters = sum(parameter.numel() for parameter in model.parameters())
                if parameters != int(config["parameters"]):
                    raise RuntimeError(
                        f"Parameter mismatch for {system}/{name}: {parameters} != {config['parameters']}"
                    )
                updates = args.override_update_count or int(config["protocol_update_count"])
                tic = time.perf_counter()
                history = train_model(
                    model, x_train, y_train, updates, args.batch_size,
                    float(config["learning_rate"]), seed, float(config["weight_decay"]),
                )
                training_seconds = time.perf_counter() - tic
                for (shift, strength), trajectories in tests.items():
                    for state_mode in ("carry", "reset"):
                        metrics = batch_metrics(model, trajectories, scaler, device, state_mode)
                        for trajectory, values in zip(trajectories, metrics):
                            metric_rows.append(
                                {
                                    "system": system,
                                    "model": name,
                                    "train_seed": seed,
                                    "shift": shift,
                                    "strength": strength,
                                    "trajectory_seed": trajectory.seed,
                                    "state_mode": state_mode,
                                    **values,
                                }
                            )
                training_rows.append(
                    {
                        "system": system,
                        "model": name,
                        "train_seed": seed,
                        "hidden_width": int(config["hidden_width"]),
                        "parameters": parameters,
                        "learning_rate": config["learning_rate"],
                        "weight_decay": config["weight_decay"],
                        "validation_trial_id": int(config["trial_id"]),
                        "protocol_update_count": int(config["protocol_update_count"]),
                        "actual_update_count": updates,
                        "final_train_loss": history[-1],
                        "training_seconds": training_seconds,
                        "configuration_sha256": config_hash,
                    }
                )
                write_csv(metric_path, metric_rows)
                write_csv(training_path, training_rows)
                print(json.dumps(training_rows[-1], sort_keys=True))

    expected_rows = len(SYSTEMS) * len(TEST_SEEDS) * len(SHIFTS) * len(STRENGTHS) * 16 * (len(MODELS) * 2 + 1)
    unique_rows = len({metric_key(row) for row in metric_rows})
    full = bool(
        args.override_update_count == 0
        and args.test_trajectories == 16
        and args.train_sequences == 48
        and args.sequence_steps == 140
        and args.drift_step == 70
        and set(systems) == set(SYSTEMS)
        and set(models) == set(MODELS)
        and tuple(seeds) == TEST_SEEDS
        and len(metric_rows) == expected_rows
        and unique_rows == expected_rows
        and len(training_rows) == len(SYSTEMS) * len(TEST_SEEDS) * len(MODELS)
        and all(
            int(row["actual_update_count"]) == int(row["protocol_update_count"])
            for row in training_rows
        )
    )
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arguments": vars(args),
        "device": str(device),
        "torch_version": torch.__version__,
        "ncps_distribution_version": "1.0.1",
        "configuration_sha256": config_hash,
        "n_metric_rows": len(metric_rows),
        "n_unique_metric_rows": unique_rows,
        "expected_metric_rows": expected_rows,
        "n_training_rows": len(training_rows),
        "elapsed_seconds_this_invocation": time.perf_counter() - started,
        "full_protocol_complete": full,
    }
    (output / "test_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
