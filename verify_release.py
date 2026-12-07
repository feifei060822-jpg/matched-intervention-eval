"""Verify the archived experiment results. Python 3.10+; no datasets or weights needed."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

from analysis.compare_same_menu import compare, gate, qualifies, score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "revision_20261130/results"
PREV = ROOT / "revision_20261127/results/summaries"


def require(value, label):
    if not value:
        raise ValueError(label)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b, label):
    require(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-13), label)


def verify_manifest():
    manifest = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        expected, rel = line.split("  ", 1)
        p = Path(rel)
        require(not p.is_absolute() and ".." not in p.parts, "Unsafe manifest path")
        require(digest(ROOT / p) == expected, "Manifest mismatch: " + rel)
    return len(manifest)


def verify_blind():
    report, _ = compare(RESULTS / "blind")
    require(report == read(ROOT / "analysis/results/same_menu_summary.json"), "Table 1B differs")
    total = report["all"]
    require(total["n"] == 210, "Blind trial count")
    print(f"Matched-menu: {total['locked']['verified']}/{total['n']} verified (locked); "
          f"{total['minimum']['verified']}/{total['n']} verified (validation minimum)")
    for name in ("stable", "second shift"):
        # Exact labels are read from the archive; print the two no-transfer controls.
        matches = [r for k, r in report["by_stratum"].items() if name in k.lower()]
        for r in matches:
            print(f"  {name}: harm {r['locked']['harmful']}/{r['n']} vs {r['minimum']['harmful']}/{r['n']}")


def verify_route():
    route = RESULTS / "route"
    locked = read(route / "locked_choices.json")["decisions"]
    raw = read(route / "test_day_losses.json")
    summary = read(route / "summary.json")
    require(digest(route / "locked_choices.json") == summary["receipt_sha256"], "Route receipt")
    dates = [datetime.strptime(d, "%Y%m%d") for s in ("train", "valid", "test") for d in summary[s]]
    require(sorted(dates) == dates and len({day + timedelta(days=i) for day in dates for i in range(7)}) == 56,
            "Abilene weeks overlap or are out of order")
    require(len(locked) == len(raw) == 56, "Route replay count")
    for a, b in zip(locked, raw, strict=True):
        require(all(a[k] == b[k] for k in ("id", "phase", "permission", "decision", "validation")),
                "Route choice altered after lock")
        receipt, val = a["decision"], a["validation"]
        eligible = receipt["eligible"]
        if a["permission"] == "no flag":
            require(not any(m.startswith("flag") for m in eligible), "Flags leaked into no-flag menu")
        require(all(len(val[k]) == 14 and len(b["loss"][k]) == 28 for k in ("retain", *eligible)),
                "Route pairing count")
        margin = receipt["margin"]
        close(margin, .02*fmean(val["retain"]), "Route margin")
        action, ties = gate(val, eligible, margin)
        require((action, ties) == (receipt["selected"], receipt["near_ties"]), "Route selection")
        audited = score(b["loss"], action, margin)
        require(audited["verified"] == b["audit"]["supported"] and audited["harmful"] == b["audit"]["harmful"],
                "Route verification")
    for s in summary["summary"]:
        group = [r for r in raw if (r["phase"], r["permission"]) == (s["phase"], s["permission"])]
        require(len(group) == s["cuts"] == 14, "Route cut count")
        require(sum(p["audit"]["supported"] for p in group) == s["supported"], "Route repair count")
        for k, mean in s["loss"].items():
            close(mean, fmean(fmean(r["loss"][r["decision"]["selected"] if k == "selected" else k])
                              for r in group), "Route held-out mean")
        if s["permission"] == "no flag":
            require(s["loss"]["pooled AR3"] < s["loss"]["selected"], "No-flag comparator")
            print(f"Abilene {s['phase']}, no flag: pooled AR3 {s['loss']['pooled AR3']:.3f}, "
                  f"locked policy {s['loss']['selected']:.3f}")


def verify_states():
    legacy = read(PREV / "controlled.json")
    for system in ("decay", "cubic"):
        folder = RESULTS / "state" / system
        lock, raw, summary = [read(folder/n) for n in ("locked_fits.json", "test_trajectory_scores.json", "summary.json")]
        require(digest(folder / "locked_fits.json") == raw["receipt_sha256"] == summary["receipt_sha256"],
                "State receipt")
        require(len(raw["trajectory_ids"]) == 32 and len(lock["fits"]) == len(raw["held"]) == 12 and
                not (set(lock["train"]) | set(lock["validation"])) & set(raw["trajectory_ids"]), "State fit/trajectory split")
        for fit, test in zip(lock["fits"], raw["held"], strict=True):
            require((fit["seed"], fit["regime"]) == (test["seed"], test["regime"]) and len(fit["history"]) == 1000,
                    "State training metadata")
        for regime, shifts in summary["summary"].items():
            tests = [t["rows"] for t in raw["held"] if t["regime"] == regime]
            require(len(tests) == 6, "State paired fitting seeds")
            for shift, policies in shifts.items():
                for p, metrics in policies.items():
                    for k, expected in metrics.items():
                        vals = [t[shift][p][k] for t in tests]
                        require(all(len(v) == 32 for v in vals), "State score vector")
                        close(fmean(fmean(v) for v in vals), expected, "State summary")
            for t in tests:
                for p in t["none"]:
                    a, b = t["none"][p], t["conflict"][p]
                    require(a["squared"] == b["squared"], "Fixed input target-flip path")
                    require(all(math.isclose(x,-y,rel_tol=2e-6,abs_tol=2e-7)
                                for x,y in zip(a["product"], b["product"], strict=True)), "Target-flip cross term")
        for family in ("cfc_dt", "ltc_dt", "gru_dt", "lstm_dt"):
            projected = read(ROOT / "records/legacy_state" / f"{system}_{family}.json")
            maps = defaultdict(dict)
            for seed, trajectory, shift, policy, nmse in projected["rows"]:
                xy = (seed, trajectory)
                require(xy not in maps[shift, policy], "Duplicate legacy score")
                maps[shift, policy][xy] = nmse
            for shift, estimates in legacy[system][family]["carry_minus_reset"].items():
                a, b = maps[shift, "carry"], maps[shift, "reset"]
                require(len(a) == len(b) == 20*32 and set(a) == set(b), "Legacy state pairing")
                close(fmean(a[x] - b[x] for x in a), estimates["mean"], "Legacy state contrast")
        print(f"State {system}: 12 frozen fit/policy records, 32 trajectories per fit; paired S4 means verified")


def verify_readout():
    folder = RESULTS / "readout"
    lock, raw, summary = [read(folder/n) for n in ("locked_settings.json", "test_trajectory_losses.json", "summary.json")]
    require(digest(folder / "locked_settings.json") == summary["receipt_sha256"], "Readout receipt")
    require(len(summary["rows"]) == len(raw["rows"]) == 2*37*9, "Readout score count")
    for s, entry in lock.items():
        paths = raw["trajectory_seeds"][s]
        require(len(paths) == 48 and not set(paths) & set(entry["paths"]), "Readout validation-test split")
        for m, candidates in entry["trials"].items():
            require(min(candidates, key=lambda x: (fmean(x["scores"]), x["setting"]))["setting"] == entry["selected"][m],
                    "Readout settings")
    for a, b in zip(raw["rows"], summary["rows"], strict=True):
        require(all(a[k] == b[k] for k in b), "Readout score linkage")
        require(len(a["losses"]) == 6 and all(len(v) == 48 for v in a["losses"]), "Readout seed pairing")
        close(fmean(fmean(row) for row in a["losses"]) / a["reference_power"], a["nrmse2"],
              "Readout held-out mean")
    print("Readout: 666 method/condition cells, six fits and 48 scored trajectories per system")


if __name__ == "__main__":
    print(f"Verified {verify_manifest()} file hashes")
    verify_blind()
    verify_route()
    verify_states()
    verify_readout()
