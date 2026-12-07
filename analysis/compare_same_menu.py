"""Reconstruct Table 1B from frozen validation ledgers and matched test blocks.

Python standard library only. Run from any directory:
    python compare_same_menu.py --source PATH_TO_RESULTS_BLIND --out PATH_TO_OUTPUT
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def index(rows):
    result = {tuple(r["id"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate trial ID")
    return result


def check_losses(scores, menu, size):
    if set(scores) != set(menu):
        raise ValueError("The archived loss policies and eligible menu differ")
    for v in scores.values():
        if len(v) != size or not all(math.isfinite(x) and x >= 0 for x in v):
            raise ValueError("Found incomplete or invalid paired loss vectors")


def block_gain(scores, action):
    difference = [a-b for a,b in zip(scores["retain"], scores[action], strict=True)]
    return fmean(difference), sum(d > 0 for d in difference), len(difference)


def qualifies(gain, wins, blocks, margin):
    return blocks >= 3 and gain > 0 and gain >= margin and 3*wins >= 2*blocks


def gate(validation, ordered, margin):
    passing = []
    for a in ordered:
        g, w, n = block_gain(validation, a)
        if qualifies(g, w, n, margin):
            passing.append((a, g))
    if not passing:
        return "retain", []
    best = max(g for _, g in passing)
    near = [a for a,g in passing if best-g <= margin]
    return near[0], near


def minimum_validation(validation, menu):
    # Menu is retain first and then alternatives in immutable validation order.
    return min(menu, key=lambda p: fmean(validation[p]))


def score(scores, a, margin):
    g, w, n = block_gain(scores, a)
    return dict(policy=a, mse=fmean(scores[a]), mean_gain=g, wins=w,
                verified=qualifies(g,w,n,margin), harmful=g<0)


def aggregate(trials):
    n = len(trials)
    out = {"n": n, "different_choices": sum(r["locked"]["policy"] != r["minimum"]["policy"] for r in trials)}
    for k in ("locked","minimum"):
        chosen = [r[k] for r in trials]
        out[k] = {
            "mean_test_mse": fmean(r["mse"] for r in chosen),
            "verified": sum(r["verified"] for r in chosen),
            "harmful": sum(r["harmful"] for r in chosen),
            "retained": sum(r["policy"] == "retain" for r in chosen),
            "selected_policies": dict(sorted(Counter(r["policy"] for r in chosen).items())),
        }
    out["verified_in_both"] = sum(r["locked"]["verified"] and r["minimum"]["verified"] for r in trials)
    out["harm_in_both"] = sum(r["locked"]["harmful"] and r["minimum"]["harmful"] for r in trials)
    out["mean_test_mse_minimum_minus_locked"] = fmean(r["minimum"]["mse"]-r["locked"]["mse"] for r in trials)
    return out


def compare(source):
    inputs = {p: source/p for p in ("locked_choices.json","test_blocks.json","summary.json")}
    sha = {p: sha256(path.read_bytes()).hexdigest() for p,path in inputs.items()}
    v = index(load(inputs["locked_choices.json"]))
    t = index(load(inputs["test_blocks.json"]))
    original = load(inputs["summary.json"])
    assert sha["locked_choices.json"] == original["receipt_sha256"]
    assert set(v) == set(t) and len(v) == 210
    strata = {r["case"]: [] for r in original["strata"] if r["case"] != "All"}
    rows = []
    for k in sorted(v):
        val, test = v[k], t[k]
        decision, audited = val["decision"], test["audit"]
        assert decision == test["decision"]
        eligible = decision["eligible"]
        menu = ("retain", *eligible)
        assert len(set(menu)) == len(menu)
        check_losses(val["validation"], menu, 8)
        check_losses(test["loss"], menu, 12)
        margin = decision["margin"]
        assert math.isclose(margin, 0.02*fmean(val["validation"]["retain"]), rel_tol=1e-14)
        recovered, near = gate(val["validation"], eligible, margin)
        assert recovered == decision["selected"] == audited["selected"] and near == decision["near_ties"]
        naive = minimum_validation(val["validation"], menu)
        r = {
            "id": list(k),
            "stratum": test["case"],
            "verification_margin": margin,
            "retain_test_mse": fmean(test["loss"]["retain"]),
            "locked": score(test["loss"], recovered, margin),
            "minimum": score(test["loss"], naive, margin),
        }
        assert r["locked"]["verified"] == audited["supported"]
        assert r["locked"]["harmful"] == audited["harmful"]
        for key in ("locked","minimum"):
            r[key]["validation_mse"] = fmean(val["validation"][r[key]["policy"]])
        rows.append(r)
        strata[r["stratum"]].append(r)
    assert len(strata) == 7 and all(len(rr)==30 for rr in strata.values())
    by_stratum = {c: aggregate(rr) for c,rr in strata.items()}
    combined = aggregate(rows)
    # Equal trial count per stratum makes both weighting implementations agree.
    for key in ("locked","minimum"):
        assert math.isclose(combined[key]["mean_test_mse"], fmean(a[key]["mean_test_mse"] for a in by_stratum.values()), rel_tol=1e-14)
    checks = {row["case"]:row for row in original["strata"]}
    for c, d in {**by_stratum,"All":combined}.items():
        assert d["n"] == checks[c]["n"]
        assert d["locked"]["verified"] == checks[c]["supported"]
        assert d["locked"]["harmful"] == checks[c]["harmful"]
        assert math.isclose(d["locked"]["mean_test_mse"], checks[c]["mean"]["selected"], rel_tol=1e-14)
    return {
        "analysis": "post hoc, paired by trial",
        "excluded_trials": 0,
        "input_sha256": sha,
        "by_stratum": by_stratum,
        "all": combined,
    }, rows


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=here.parent.parent/"revision_20261130/results/blind")
    parser.add_argument("--out", type=Path, default=here/"results")
    args = parser.parse_args()
    summary, rows = compare(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"same_menu_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    names = ["policy","validation_mse","mse","mean_gain","wins","verified","harmful"]
    with (args.out/"same_menu_trials.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["case_id","trial","stratum","verification_margin","retain_test_mse"]+
                   [f"{p}_{n}" for p in ("locked","minimum") for n in names])
        for r in rows:
            w.writerow(r["id"]+[r["stratum"],r["verification_margin"],r["retain_test_mse"]]+
                       [r[p][n] for p in ("locked","minimum") for n in names])
    columns = ("mean_test_mse","verified","harmful","retained")
    for c,r in {**summary["by_stratum"],"all":summary["all"]}.items():
        print(c, r["n"], *(tuple(r[k][col] for col in columns) for k in ("locked","minimum")),
              "verified by both",r["verified_in_both"],"harm by both",r["harm_in_both"],
              "different choices",r["different_choices"])


if __name__ == "__main__":
    main()
