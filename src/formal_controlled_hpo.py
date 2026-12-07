"""Validation-only HPO for the controlled liquid-adaptation audit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from official_liquid_state_audit import (
    DiscreteForecaster,
    OfficialLiquidForecaster,
    evaluate,
    fit_scaler,
    generate_audit_trajectory,
    tensorize,
    train_model,
    write_csv,
)
from pilot_liquid_shift import seed_everything


SYSTEMS = ("decay", "cubic")
FAMILIES = ("cfc", "ltc", "gru", "lstm")
SHIFTS = ("timewarp", "observation", "dynamics", "conflict")
STRENGTHS = ("mild", "strong")
SELECTION_SEEDS = (41, 43, 47)
BUDGETS = (1200, 2500)
LEARNING_RATES = (5e-4, 1e-3, 2e-3)
UPDATE_COUNTS = (350, 700)
WEIGHT_DECAYS = (0.0, 1e-5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--systems", default=",".join(SYSTEMS))
    p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--selection-seeds", default=",".join(map(str, SELECTION_SEEDS)))
    p.add_argument("--max-trials", type=int, default=12)
    p.add_argument("--validation-trajectories", type=int, default=4)
    p.add_argument("--train-sequences", type=int, default=48)
    p.add_argument("--sequence-steps", type=int, default=140)
    p.add_argument("--drift-step", type=int, default=70)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--override-update-count", type=int, default=0,
                   help="Smoke-test only; replaces protocol update count.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default="results/formal_controlled_hpo_v001")
    return p.parse_args()


def make_model(family: str, hidden: int, dt_reference: float):
    if family == "cfc":
        return OfficialLiquidForecaster("cfc", hidden, dt_reference, gap_blind=False)
    if family == "ltc":
        return OfficialLiquidForecaster("ltc", hidden, dt_reference, gap_blind=False)
    if family in {"gru", "lstm"}:
        return DiscreteForecaster(family, hidden)
    raise ValueError(family)


def matched_width(family: str, target: int) -> tuple[int, int]:
    candidates = []
    for hidden in range(4, 97):
        model = make_model(family, hidden, 1.0)
        parameters = sum(p.numel() for p in model.parameters())
        candidates.append((abs(parameters - target), hidden, parameters))
    _, hidden, parameters = min(candidates, key=lambda item: (item[0], item[1]))
    return hidden, parameters


def evaluate_carry_batch(
    model: torch.nn.Module,
    trajectories: list,
    scaler,
    device: torch.device,
) -> list[dict[str, float]]:
    """Evaluate independent equal-length trajectories with carried state.

    A full-sequence forward pass is algebraically equivalent to repeated
    ``step`` calls with the returned hidden state, but avoids Python overhead.
    The test protocol uses the scalar ``evaluate`` routine for reset-state
    controls; this helper is only for carry-mode validation selection.
    """
    inputs = torch.from_numpy(
        np.stack([scaler.inputs(trajectory) for trajectory in trajectories])
    ).to(device)
    model.eval()
    with torch.no_grad():
        predictions, _ = model(inputs)
    predictions = predictions.detach().cpu().numpy() * scaler.x_std + scaler.x_mean
    rows = []
    for prediction, trajectory in zip(predictions, trajectories):
        error = ((prediction - trajectory.y) / scaler.x_std) ** 2
        drift = trajectory.drift_step
        rows.append(
            {
                "pre_nmse": float(error[max(0, drift - 30):drift].mean()),
                "post_nmse": float(error[drift:].mean()),
                "early_post_nmse": float(
                    error[drift:min(len(error), drift + 30)].mean()
                ),
                "late_post_nmse": float(
                    error[max(drift, len(error) - 30):].mean()
                ),
            }
        )
    return rows


def trials() -> list[dict]:
    records = []
    trial_id = 0
    for budget_i, budget in enumerate(BUDGETS):
        for lr_i, lr in enumerate(LEARNING_RATES):
            for updates_i, updates in enumerate(UPDATE_COUNTS):
                records.append(
                    {
                        "trial_id": trial_id,
                        "target_parameters": budget,
                        "learning_rate": lr,
                        "weight_decay": WEIGHT_DECAYS[(budget_i + lr_i + updates_i) % 2],
                        "update_count": updates,
                    }
                )
                trial_id += 1
    assert len(records) == 12
    return records


def load_rows(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        return pd.read_csv(path).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def fit_key(row: dict) -> tuple[str, str, int, int]:
    return row["system"], row["family"], int(row["trial_id"]), int(row["selection_seed"])


def select_configurations(rows: list[dict], selection_seeds: list[int], max_trials: int) -> dict:
    frame = pd.DataFrame(rows)
    selected = {}
    if frame.empty:
        return selected
    summary = (
        frame.groupby(
            ["system", "family", "trial_id", "target_parameters", "hidden_width", "parameters",
             "learning_rate", "weight_decay", "protocol_update_count"],
            as_index=False,
        )
        .agg(
            validation_post_nmse_mean=("validation_post_nmse", "mean"),
            validation_early_post_nmse_mean=("validation_early_post_nmse", "mean"),
            n_selection_seeds=("selection_seed", "nunique"),
        )
    )
    for (system, family), group in summary.groupby(["system", "family"]):
        complete = group[group.n_selection_seeds == len(selection_seeds)].copy()
        if complete.empty:
            continue
        complete = complete.sort_values(
            ["validation_post_nmse_mean", "validation_early_post_nmse_mean", "parameters", "trial_id"],
            ascending=[True, True, True, True],
        )
        best = complete.iloc[0].to_dict()
        best["complete_trial_count"] = int(len(complete))
        best["expected_trial_count"] = int(max_trials)
        best["selection_seeds"] = selection_seeds
        best["selection_rule"] = (
            "post_nmse asc, early_post_nmse asc, parameters asc, trial_id asc"
        )
        selected.setdefault(system, {})[family] = best
    return selected


def main() -> None:
    args = parse_args()
    systems = [item.strip() for item in args.systems.split(",") if item.strip()]
    families = [item.strip() for item in args.families.split(",") if item.strip()]
    selection_seeds = [int(item) for item in args.selection_seeds.split(",")]
    if set(systems) - set(SYSTEMS):
        raise ValueError(f"Unknown systems: {systems}")
    if set(families) - set(FAMILIES):
        raise ValueError(f"Unknown families: {families}")
    if not 1 <= args.max_trials <= 12:
        raise ValueError("--max-trials must be in [1, 12]")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    trial_path = out / "validation_trial_metrics.csv"
    cell_path = out / "validation_cell_metrics.csv"
    training_path = out / "training_metrics.csv"
    trial_rows = load_rows(trial_path)
    cell_rows = load_rows(cell_path)
    training_rows = load_rows(training_path)
    completed = {fit_key(row) for row in trial_rows}
    device = torch.device(args.device)
    started = time.perf_counter()

    for system in systems:
        for family in families:
            for trial in trials()[: args.max_trials]:
                hidden, expected_parameters = matched_width(family, trial["target_parameters"])
                for selection_seed in selection_seeds:
                    key = (system, family, trial["trial_id"], selection_seed)
                    if key in completed:
                        continue
                    seed_everything(selection_seed)
                    training_data = [
                        generate_audit_trajectory(
                            system,
                            "none",
                            "mild",
                            400_000_000 + selection_seed * 100_000 + i,
                            args.drift_step,
                            args.drift_step,
                        )
                        for i in range(args.train_sequences)
                    ]
                    scaler = fit_scaler(training_data)
                    x_train, y_train = tensorize(training_data, scaler, device)
                    model = make_model(family, hidden, scaler.dt_mean).to(device)
                    parameters = sum(p.numel() for p in model.parameters())
                    if parameters != expected_parameters:
                        raise RuntimeError("Parameter count changed after scaler construction.")
                    actual_updates = args.override_update_count or trial["update_count"]
                    tic = time.perf_counter()
                    history = train_model(
                        model,
                        x_train,
                        y_train,
                        actual_updates,
                        args.batch_size,
                        trial["learning_rate"],
                        selection_seed,
                        trial["weight_decay"],
                    )
                    training_seconds = time.perf_counter() - tic

                    fit_cells = []
                    for shift_i, shift in enumerate(SHIFTS):
                        for strength_i, strength in enumerate(STRENGTHS):
                            trajectories = [
                                generate_audit_trajectory(
                                    system,
                                    shift,
                                    strength,
                                    600_000_000
                                    + selection_seed * 100_000
                                    + shift_i * 10_000
                                    + strength_i * 1_000
                                    + i,
                                    args.sequence_steps,
                                    args.drift_step,
                                )
                                for i in range(args.validation_trajectories)
                            ]
                            evaluated = evaluate_carry_batch(model, trajectories, scaler, device)
                            cell = {
                                "system": system,
                                "family": family,
                                "trial_id": trial["trial_id"],
                                "selection_seed": selection_seed,
                                "shift": shift,
                                "strength": strength,
                                "n_validation_trajectories": len(trajectories),
                                "post_nmse": float(np.mean([row["post_nmse"] for row in evaluated])),
                                "early_post_nmse": float(np.mean([row["early_post_nmse"] for row in evaluated])),
                                "late_post_nmse": float(np.mean([row["late_post_nmse"] for row in evaluated])),
                                "pre_nmse": float(np.mean([row["pre_nmse"] for row in evaluated])),
                            }
                            fit_cells.append(cell)
                    cell_rows.extend(fit_cells)
                    trial_row = {
                        "system": system,
                        "family": family,
                        "trial_id": trial["trial_id"],
                        "selection_seed": selection_seed,
                        "target_parameters": trial["target_parameters"],
                        "hidden_width": hidden,
                        "parameters": parameters,
                        "learning_rate": trial["learning_rate"],
                        "weight_decay": trial["weight_decay"],
                        "protocol_update_count": trial["update_count"],
                        "actual_update_count": actual_updates,
                        "validation_post_nmse": float(np.mean([row["post_nmse"] for row in fit_cells])),
                        "validation_early_post_nmse": float(np.mean([row["early_post_nmse"] for row in fit_cells])),
                        "validation_late_post_nmse": float(np.mean([row["late_post_nmse"] for row in fit_cells])),
                    }
                    trial_rows.append(trial_row)
                    training_rows.append(
                        {
                            **{key: trial_row[key] for key in (
                                "system", "family", "trial_id", "selection_seed", "target_parameters",
                                "hidden_width", "parameters", "learning_rate", "weight_decay",
                                "protocol_update_count", "actual_update_count",
                            )},
                            "final_train_loss": history[-1],
                            "training_seconds": training_seconds,
                        }
                    )
                    completed.add(key)
                    write_csv(cell_path, cell_rows)
                    write_csv(trial_path, trial_rows)
                    write_csv(training_path, training_rows)
                    print(json.dumps(trial_row, sort_keys=True))

    selected = select_configurations(trial_rows, selection_seeds, args.max_trials)
    frame = pd.DataFrame(trial_rows)
    requested_complete = True
    for system in systems:
        for family in families:
            group = frame[(frame.system == system) & (frame.family == family)]
            if len(group.drop_duplicates(["trial_id", "selection_seed"])) != args.max_trials * len(selection_seeds):
                requested_complete = False
    full_complete = True
    for system in SYSTEMS:
        for family in FAMILIES:
            group = frame[(frame.system == system) & (frame.family == family)]
            if len(group.drop_duplicates(["trial_id", "selection_seed"])) != 12 * len(SELECTION_SEEDS):
                full_complete = False
            elif not (group.actual_update_count == group.protocol_update_count).all():
                full_complete = False
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arguments": vars(args),
        "elapsed_seconds_this_invocation": time.perf_counter() - started,
        "requested_block_complete": requested_complete,
        "full_protocol_complete": full_complete,
        "selected": selected,
    }
    (out / "selected_configurations.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
