"""Validation-only hyperparameter selection for the real-stream audit.

The test split is never loaded into an evaluation loop.  Results are written
after every completed fit so an interrupted run can be resumed safely.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from pilot_liquid_shift import seed_everything
from real_stream_audit import (
    DiscreteClassifier,
    MLPClassifier,
    OfficialClassifier,
    chunks,
    load_electricity,
    load_gas,
    metrics,
    torch_probabilities,
    train_torch,
    write_csv,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("cfc", "ltc", "gru", "lstm", "mlp")
DEFAULT_SELECTION_SEEDS = (41, 43, 47)
BUDGETS = {"electricity": (4000, 8000), "gas": (6000, 12000)}
LEARNING_RATES = (5e-4, 1e-3, 2e-3)
TRAIN_UPDATES = (350, 700)
WEIGHT_DECAYS = (0.0, 1e-5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="electricity,gas")
    p.add_argument("--models", default=",".join(MODEL_NAMES))
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SELECTION_SEEDS)))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-trials", type=int, default=12)
    p.add_argument("--override-train-steps", type=int, default=0,
                   help="Smoke-test only: replace preregistered update counts.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default="results/formal_real_hpo_v001")
    return p.parse_args()


def factory(name: str, input_dim: int, hidden: int, classes: int):
    if name in {"cfc", "ltc"}:
        return OfficialClassifier(name, input_dim, hidden, classes)
    if name in {"gru", "lstm"}:
        return DiscreteClassifier(name, input_dim, hidden, classes)
    if name == "mlp":
        return MLPClassifier(input_dim, hidden, classes)
    raise ValueError(name)


def matched_model(name: str, input_dim: int, classes: int, target: int):
    max_width = 2048 if name == "mlp" else 96
    candidates = []
    for hidden in range(4, max_width + 1):
        model = factory(name, input_dim, hidden, classes)
        parameters = sum(p.numel() for p in model.parameters())
        candidates.append((abs(parameters - target), hidden, parameters))
    _, hidden, parameters = min(candidates, key=lambda item: (item[0], item[1]))
    return factory(name, input_dim, hidden, classes), hidden, parameters


def candidate_trials(dataset: str) -> list[dict]:
    trials = []
    trial_id = 0
    for budget_i, budget in enumerate(BUDGETS[dataset]):
        for lr_i, lr in enumerate(LEARNING_RATES):
            for steps_i, steps in enumerate(TRAIN_UPDATES):
                weight_decay = WEIGHT_DECAYS[(budget_i + lr_i + steps_i) % 2]
                trials.append(
                    {
                        "trial_id": trial_id,
                        "target_parameters": budget,
                        "learning_rate": lr,
                        "weight_decay": weight_decay,
                        "train_steps": steps,
                    }
                )
                trial_id += 1
    assert len(trials) == 12
    return trials


def load_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict("records")


def key(row: dict) -> tuple[str, str, int, int]:
    return row["dataset"], row["model"], int(row["trial_id"]), int(row["selection_seed"])


def select_configs(rows: list[dict], expected_seeds: list[int], expected_trials: int) -> dict:
    df = pd.DataFrame(rows)
    selected = {}
    if df.empty:
        return selected
    for (dataset, model), group in df.groupby(["dataset", "model"]):
        summary = (
            group.groupby(
                ["trial_id", "target_parameters", "hidden_width", "parameters",
                 "learning_rate", "weight_decay", "train_steps"],
                as_index=False,
            )
            .agg(
                macro_f1_mean=("macro_f1", "mean"),
                balanced_accuracy_mean=("balanced_accuracy", "mean"),
                log_loss_mean=("log_loss", "mean"),
                n_selection_seeds=("selection_seed", "nunique"),
            )
        )
        complete = summary[summary.n_selection_seeds == len(expected_seeds)].copy()
        if complete.empty:
            continue
        complete = complete.sort_values(
            ["macro_f1_mean", "balanced_accuracy_mean", "log_loss_mean", "trial_id"],
            ascending=[False, False, True, True],
        )
        best = complete.iloc[0].to_dict()
        best["complete_trial_count"] = int(len(complete))
        best["expected_trial_count"] = int(expected_trials)
        best["selection_seeds"] = expected_seeds
        best["selection_rule"] = "macro_f1 desc, balanced_accuracy desc, log_loss asc, trial_id asc"
        selected.setdefault(dataset, {})[model] = best
    return selected


def main() -> None:
    args = parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    if set(datasets) - set(BUDGETS):
        raise ValueError(f"Unknown datasets: {sorted(set(datasets) - set(BUDGETS))}")
    if set(models) - set(MODEL_NAMES):
        raise ValueError(f"Unknown models: {sorted(set(models) - set(MODEL_NAMES))}")
    if args.max_trials < 1 or args.max_trials > 12:
        raise ValueError("--max-trials must be between 1 and 12")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "validation_trial_metrics.csv"
    rows = load_existing(metrics_path)
    completed = {key(row) for row in rows}
    device = torch.device(args.device)
    loaders = {"electricity": load_electricity, "gas": load_gas}
    started = time.perf_counter()

    for dataset in datasets:
        x, y, train_range, val_range, _, classes, seq_len, _ = loaders[dataset]()
        train_start, train_end = train_range
        val_start, val_end = val_range
        x_train, y_train = x[train_start:train_end], y[train_start:train_end]
        x_val, y_val = x[val_start:val_end], y[val_start:val_end]
        x_seq, y_seq = chunks(x_train, y_train, seq_len)
        input_dim = x.shape[1]

        for model_name in models:
            for trial in candidate_trials(dataset)[: args.max_trials]:
                actual_steps = args.override_train_steps or trial["train_steps"]
                for seed in seeds:
                    row_key = (dataset, model_name, trial["trial_id"], seed)
                    if row_key in completed:
                        continue
                    seed_everything(seed)
                    model, hidden, parameters = matched_model(
                        model_name, input_dim, classes, trial["target_parameters"]
                    )
                    model = model.to(device)
                    tic = time.perf_counter()
                    history = train_torch(
                        model,
                        x_seq,
                        y_seq,
                        actual_steps,
                        args.batch_size,
                        trial["learning_rate"],
                        trial["weight_decay"],
                        seed,
                        device,
                    )
                    carry = model_name != "mlp"
                    probability = torch_probabilities(model, x_val, carry=carry, device=device)
                    row = {
                        "dataset": dataset,
                        "model": model_name,
                        "trial_id": trial["trial_id"],
                        "selection_seed": seed,
                        "target_parameters": trial["target_parameters"],
                        "hidden_width": hidden,
                        "parameters": parameters,
                        "learning_rate": trial["learning_rate"],
                        "weight_decay": trial["weight_decay"],
                        "train_steps": actual_steps,
                        "protocol_train_steps": trial["train_steps"],
                        "state_mode": "reset" if model_name == "mlp" else "carry",
                        "final_train_loss": history[-1],
                        "training_seconds": time.perf_counter() - tic,
                        **metrics(y_val, probability),
                    }
                    rows.append(row)
                    completed.add(row_key)
                    write_csv(metrics_path, rows)
                    print(json.dumps(row, sort_keys=True))

    selected = select_configs(rows, seeds, args.max_trials)
    result_frame = pd.DataFrame(rows)
    requested_block_complete = True
    for dataset in datasets:
        for model_name in models:
            block = result_frame[
                (result_frame.dataset == dataset) & (result_frame.model == model_name)
            ]
            expected = args.max_trials * len(seeds)
            if len(block.drop_duplicates(["trial_id", "selection_seed"])) != expected:
                requested_block_complete = False
    full_protocol_complete = True
    for dataset in BUDGETS:
        for model_name in MODEL_NAMES:
            block = result_frame[
                (result_frame.dataset == dataset) & (result_frame.model == model_name)
            ]
            if len(block.drop_duplicates(["trial_id", "selection_seed"])) != 12 * len(DEFAULT_SELECTION_SEEDS):
                full_protocol_complete = False
            elif not (block.train_steps == block.protocol_train_steps).all():
                full_protocol_complete = False
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arguments": vars(args),
        "elapsed_seconds_this_invocation": time.perf_counter() - started,
        "requested_block_complete": requested_block_complete,
        "full_protocol_complete": full_protocol_complete,
        "selected": selected,
    }
    (out / "selected_configurations.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
