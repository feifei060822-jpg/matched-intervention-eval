"""Pilot audit on Electricity and UCI Gas Sensor Drift streams."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ncps.torch import CfC, LTC
from sklearn.datasets import load_svmlight_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from pilot_liquid_shift import seed_everything


ROOT = Path(__file__).resolve().parents[1]


class OfficialClassifier(nn.Module):
    def __init__(self, kind: str, input_dim: int, hidden: int, classes: int):
        super().__init__()
        self.kind = kind
        if kind == "cfc":
            self.rnn = CfC(
                input_dim, hidden, return_sequences=True, batch_first=True,
                backbone_units=hidden, backbone_layers=1, backbone_dropout=0,
            )
        elif kind == "ltc":
            self.rnn = LTC(input_dim, hidden, return_sequences=True, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, classes)

    def forward(self, seq, hx=None):
        out, hx = self.rnn(seq, hx=hx)
        return self.head(out), hx


class DiscreteClassifier(nn.Module):
    def __init__(self, kind: str, input_dim: int, hidden: int, classes: int):
        super().__init__()
        if kind == "gru":
            self.rnn = nn.GRU(input_dim, hidden, batch_first=True)
        elif kind == "lstm":
            self.rnn = nn.LSTM(input_dim, hidden, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, classes)

    def forward(self, seq, hx=None):
        out, hx = self.rnn(seq, hx)
        return self.head(out), hx


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden: int, classes: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, classes))

    def forward(self, seq, hx=None):
        return self.net(seq), None


def chunks(x: np.ndarray, y: np.ndarray, length: int):
    n = len(x) // length
    x = x[: n * length].reshape(n, length, x.shape[1])
    y = y[: n * length].reshape(n, length)
    return x.astype(np.float32), y.astype(np.int64)


def train_torch(model, x, y, steps, batch_size, lr, weight_decay, seed, device):
    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device=device).manual_seed(seed)
    history = []
    model.train()
    for step in range(steps):
        idx = torch.randint(0, len(x_t), (min(batch_size, len(x_t)),), generator=gen, device=device)
        logits, _ = model(x_t[idx])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_t[idx].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            history.append(float(loss.detach().cpu()))
    return history


def local_permutation(n: int, block: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    for start in range(0, n, block):
        rng.shuffle(indices[start:min(n, start + block)])
    return indices


def torch_probabilities(model, x: np.ndarray, carry: bool, device, chunk_size: int = 256):
    model.eval()
    probs = []
    with torch.no_grad():
        if carry:
            hx = None
            for start in range(0, len(x), chunk_size):
                seq = torch.from_numpy(x[start:start + chunk_size]).to(device).unsqueeze(0)
                logits, hx = model(seq, hx)
                if isinstance(hx, tuple):
                    hx = tuple(h.detach() for h in hx)
                elif hx is not None:
                    hx = hx.detach()
                probs.append(torch.softmax(logits[0], dim=-1).cpu().numpy())
        else:
            for start in range(0, len(x), chunk_size):
                seq = torch.from_numpy(x[start:start + chunk_size]).to(device).unsqueeze(1)
                logits, _ = model(seq, None)
                probs.append(torch.softmax(logits[:, 0], dim=-1).cpu().numpy())
    return np.concatenate(probs)


def metrics(y: np.ndarray, prob: np.ndarray):
    pred = prob.argmax(axis=1)
    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, prob, labels=np.arange(prob.shape[1]))),
        "accuracy": float(np.mean(pred == y)),
    }
    if prob.shape[1] == 2 and len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, prob[:, 1]))
    return out


def load_electricity():
    path = ROOT / "data" / "real" / "river" / "Elec2" / "electricity.csv"
    df = pd.read_csv(path)
    y = (df.pop("class").to_numpy() == "UP").astype(np.int64)
    x = df.to_numpy(dtype=np.float64)
    train_end, val_end = 18126, 27188
    scaler = StandardScaler().fit(x[:train_end])
    x = np.clip(scaler.transform(x), -10, 10).astype(np.float32)
    test_blocks = [(27188, 31719), (31719, 36250), (36250, 40781), (40781, 45312)]
    return x, y, (0, train_end), (train_end, val_end), test_blocks, 2, 64, 48


def load_gas():
    files = sorted(
        (ROOT / "data" / "real" / "uci_gas_sensor_drift" / "extracted").rglob("batch*.dat"),
        key=lambda p: int(p.stem.replace("batch", "")),
    )
    loaded = [load_svmlight_file(str(p), n_features=128) for p in files]
    xs = [a.toarray() for a, _ in loaded]
    ys = [b.astype(np.int64) - 1 for _, b in loaded]
    scaler = StandardScaler().fit(xs[0])
    xs = [np.clip(scaler.transform(a), -10, 10).astype(np.float32) for a in xs]
    offsets = np.cumsum([0] + [len(a) for a in xs])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    train = (offsets[0], offsets[1])
    val = (offsets[1], offsets[2])
    tests = [(offsets[i], offsets[i + 1]) for i in range(2, 10)]
    return x, y, train, val, tests, 6, 32, None


def baseline_probabilities(kind: str, y_train, y_eval, classes: int, order: np.ndarray):
    if kind == "majority":
        counts = np.bincount(y_train, minlength=classes).astype(float) + 1e-6
        p = counts / counts.sum()
        return np.tile(p, (len(order), 1))
    if kind == "previous_label":
        prob = np.full((len(order), classes), 1e-6)
        previous = int(y_train[-1])
        for j, original_idx in enumerate(order):
            prob[j, previous] = 1.0 - (classes - 1) * 1e-6
            previous = int(y_eval[original_idx])  # label is revealed after prediction
        return prob
    raise ValueError(kind)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="electricity,gas")
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--target-parameters", type=int, default=0,
                   help="If >0, choose each architecture width closest to this parameter budget.")
    p.add_argument("--models", default="cfc,ltc,gru,lstm,mlp,logistic,majority,previous_label")
    p.add_argument("--eval-split", choices=["validation", "test"], default="test")
    p.add_argument("--train-steps", type=int, default=350)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default="results/real_stream_audit_pilot_v001")
    return p.parse_args()


def write_csv(path: Path, rows: list[dict]):
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main():
    args = parse_args()
    device = torch.device(args.device)
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    rows, training_rows = [], []
    started = time.perf_counter()
    loaders = {"electricity": load_electricity, "gas": load_gas}
    selected_models = {m.strip() for m in args.models.split(",") if m.strip()}
    allowed_models = {"cfc", "ltc", "gru", "lstm", "mlp", "logistic", "majority", "previous_label"}
    unknown = selected_models - allowed_models
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    for dataset in args.datasets.split(","):
        x, y, train_range, val_range, tests, classes, seq_len, perm_block = loaders[dataset]()
        eval_ranges = [val_range] if args.eval_split == "validation" else tests
        a, b = train_range
        x_train, y_train = x[a:b], y[a:b]
        x_seq, y_seq = chunks(x_train, y_train, seq_len)
        input_dim = x.shape[1]
        for seed in seeds:
            seed_everything(seed)
            all_factories = {
                "cfc": lambda h: OfficialClassifier("cfc", input_dim, h, classes),
                "ltc": lambda h: OfficialClassifier("ltc", input_dim, h, classes),
                "gru": lambda h: DiscreteClassifier("gru", input_dim, h, classes),
                "lstm": lambda h: DiscreteClassifier("lstm", input_dim, h, classes),
                "mlp": lambda h: MLPClassifier(input_dim, h, classes),
            }
            factories = {name: factory for name, factory in all_factories.items() if name in selected_models}
            widths = {}
            models = {}
            for name, factory in factories.items():
                if args.target_parameters > 0:
                    candidates = []
                    max_width = 2048 if name == "mlp" else 96
                    for h in range(4, max_width + 1):
                        candidate = factory(h)
                        count = sum(p.numel() for p in candidate.parameters())
                        candidates.append((abs(count - args.target_parameters), h, candidate))
                    _, width, model = min(candidates, key=lambda z: (z[0], z[1]))
                else:
                    width, model = args.hidden, factory(args.hidden)
                widths[name] = width
                models[name] = model.to(device)
            for name, model in models.items():
                tic = time.perf_counter()
                history = train_torch(
                    model, x_seq, y_seq, args.train_steps, args.batch_size,
                    args.lr, args.weight_decay, seed, device,
                )
                training_rows.append({
                    "dataset": dataset, "train_seed": seed, "model": name,
                    "hidden_width": widths[name],
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "learning_rate": args.lr, "weight_decay": args.weight_decay,
                    "train_steps": args.train_steps,
                    "final_train_loss": history[-1], "training_seconds": time.perf_counter() - tic,
                })

            logreg = None
            if "logistic" in selected_models:
                logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
                tic = time.perf_counter(); logreg.fit(x_train, y_train)
                training_rows.append({
                    "dataset": dataset, "train_seed": seed, "model": "logistic",
                    "parameters": int(logreg.coef_.size + logreg.intercept_.size),
                    "final_train_loss": float("nan"), "training_seconds": time.perf_counter() - tic,
                })

            for block_id, (start, end) in enumerate(eval_ranges, start=1):
                xb, yb = x[start:end], y[start:end]
                block_size = perm_block or len(xb)
                orders = {"original": np.arange(len(xb))}
                if args.eval_split == "test":
                    orders["permuted"] = local_permutation(len(xb), block_size, 20260722 + block_id)
                for order_name, order in orders.items():
                    xo, yo = xb[order], yb[order]
                    for name, model in models.items():
                        if args.eval_split == "validation":
                            state_modes = ["reset"] if name == "mlp" else ["carry"]
                        else:
                            state_modes = ["reset"] if name == "mlp" else ["carry", "reset"]
                        for state_mode in state_modes:
                            prob = torch_probabilities(model, xo, state_mode == "carry", device)
                            rows.append({
                                "dataset": dataset, "test_block": block_id, "train_seed": seed,
                                "model": name, "order": order_name, "state_mode": state_mode,
                                "n": len(yo), **metrics(yo, prob),
                            })
                    if logreg is not None:
                        prob = logreg.predict_proba(xo)
                        rows.append({
                            "dataset": dataset, "test_block": block_id, "train_seed": seed,
                            "model": "logistic", "order": order_name, "state_mode": "reset",
                            "n": len(yo), **metrics(yo, prob),
                        })
                    for baseline in [m for m in ["majority", "previous_label"] if m in selected_models]:
                        prob = baseline_probabilities(baseline, y_train, yb, classes, order)
                        rows.append({
                            "dataset": dataset, "test_block": block_id, "train_seed": seed,
                            "model": baseline, "order": order_name, "state_mode": "prequential",
                            "n": len(yo), **metrics(yo, prob),
                        })
    metrics_name = "validation_metrics.csv" if args.eval_split == "validation" else "block_metrics.csv"
    write_csv(out / metrics_name, rows)
    write_csv(out / "training_metrics.csv", training_rows)
    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "arguments": vars(args),
        "elapsed_seconds": time.perf_counter() - started, "n_metric_rows": len(rows),
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
