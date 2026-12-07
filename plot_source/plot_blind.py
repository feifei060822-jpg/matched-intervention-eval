"""Figure 2 from the original held-out ledger, with no new trials or tests."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "revision_20261130/results/blind"
FIG = HERE / "figures"
DESIGN = HERE / "design"
W, H = 6.79, 3.55
INK, SLATE, GRID, TINT = "#172B3B", "#5B7080", "#DCE5EB", "#F3F7FA"
BLUE, TEAL, PLUM, RUST = "#315F87", "#087C73", "#744F87", "#A04432"
ORDER = ("Supported", "Retained", "Other unconfirmed", "Harmful")
COLORS = {
    "Supported": (TEAL, "o", TEAL, .6),
    "Retained": (SLATE, "s", "white", .70),
    "Other unconfirmed": (PLUM, "D", PLUM, .6),
    "Harmful": (RUST, "X", RUST, .45),
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def close(x, y):
    if not math.isclose(x, y, rel_tol=5e-13, abs_tol=5e-14):
        raise ValueError(f"Existing numeric record does not match ledger: {x}, {y}")


def audit():
    summary = load_json(SRC / "summary.json")
    raw = load_json(SRC / "test_blocks.json")
    ids = [tuple(r["id"]) for r in raw]
    assert len(ids) == len(set(ids)) == 210
    group = summary["strata"][:-1]
    assert len(group) == 7 and all(s["n"] == 30 for s in group)
    data = []
    all_rows = []
    for i, s in enumerate(group):
        matches = sorted([r for r in raw if r["case"] == s["case"]], key=lambda r: r["id"])
        assert len(matches) == 30 and {tuple(r["id"]) for r in matches} == {(i, k) for k in range(30)}
        display = []
        for r in matches:
            selected = r["decision"]["selected"]
            a = r["audit"]
            assert selected == a["selected"]
            assert all(len(z) == 12 and all(math.isfinite(v) and v >= 0 for v in z) for z in r["loss"].values())
            if selected == "retain":
                assert not (a["supported"] or a["unsupported"] or a["harmful"])
                status = "Retained"
            elif a["supported"]:
                assert not (a["unsupported"] or a["harmful"])
                status = "Supported"
            else:
                assert a["unsupported"]
                status = "Harmful" if a["harmful"] else "Other unconfirmed"
            z = {
                "id": r["id"], "stratum": s["case"], "status": status, "selected": selected,
                "retained_mse": fmean(r["loss"]["retain"]), "locked_mse": fmean(r["loss"][selected]),
                "harmful": a["harmful"], "missed": a["missed"],
                "uniform_mse": {x["policy"]: fmean(r["loss"][x["policy"]]) for x in summary["primary"]},
            }
            all_rows.append(z)
            display.append(z)
        cnt = Counter(r["status"] for r in display)
        assert cnt["Supported"] == s["supported"] and cnt["Retained"] == s["retain"]
        assert cnt["Harmful"] == s["harmful"] and cnt["Other unconfirmed"] + cnt["Harmful"] == s["unsupported"]
        assert sum(r["missed"] for r in display) == s["missed"]
        retained = fmean(r["retained_mse"] for r in display)
        locked = fmean(r["locked_mse"] for r in display)
        close(retained, s["mean"]["retain"])
        close(locked, s["mean"]["selected"])
        assert retained > 0 and locked > 0
        data.append(dict(stratum=s["case"].capitalize(), outcomes={k:cnt[k] for k in ORDER},
                         retained_mse=retained, locked_mse=locked, trials=display))
    for z in summary["primary"]:
        close(fmean(r["uniform_mse"][z["policy"]] - r["locked_mse"] for r in all_rows), z["gain"])
        assert z["ci"][0] < z["gain"] < z["ci"][1]
    totals = Counter(r["status"] for r in all_rows)
    count = dict(n=len(all_rows), supported=totals["Supported"],
                 unconfirmed=totals["Other unconfirmed"] + totals["Harmful"], retained=totals["Retained"])
    assert count == {k:summary["strata"][-1][v] for k,v in
                     [("n", "n"), ("supported", "supported"), ("unconfirmed", "unsupported"), ("retained", "retain")]}
    assert sum(r["missed"] for r in all_rows) == 1
    DESIGN.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    write_json(DESIGN / "verified_outcomes.json", count)
    write_json(FIG / "Figure_2.source.json", {
        "source_files": {p.name: sha256(p.read_bytes()).hexdigest() for p in (SRC / "summary.json", SRC / "test_blocks.json")},
        "sampling_unit": "independent trial with 12 matched held-out blocks",
        "excluded_trials": 0, "n": count["n"], "strata": data, "primary": summary["primary"],
        "intervals": "as archived, 4,000 stratified paired bootstrap draws; no new significance test",
    })
    return data, summary["primary"]


def label(fig, letter, name, x, y):
    fig.text(x, y, letter, fontsize=10.4, fontweight="bold", ha="left", va="baseline")
    fig.text(x+.030, y, name, fontsize=9.65, fontweight="bold", ha="left", va="baseline")


def guides(ax, rows):
    for j in rows:
        if j % 2 == 0:
            ax.axhspan(j-.44, j+.44, color=TINT, ec="none", zorder=0)


def checked_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w, h = fig.canvas.get_width_height()
    for obj in fig.findobj(match=mpl.text.Text):
        if not obj.get_text() or not obj.get_visible():
            continue
        bb = obj.get_window_extent(renderer)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > w+1 or bb.y1 > h+1:
            raise ValueError(f"Text outside the plot: {obj.get_text()}: {bb.bounds}")


def main():
    data, primary = audit()
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.labelsize": 8.15, "axes.linewidth": .64, "axes.edgecolor": SLATE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.major.size": 2.8, "xtick.major.width": .63, "ytick.major.size": 0,
        "xtick.color": SLATE, "ytick.color": INK, "xtick.labelsize": 7.65, "ytick.labelsize": 8.55,
        "axes.axisbelow": True, "legend.fontsize": 8.0, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(W,H), facecolor="white")
    ax_a = fig.add_axes([.172,.523,.405,.360])
    ax_b = fig.add_axes([.625,.523,.351,.360],sharey=ax_a)
    ax_c = fig.add_axes([.172,.115,.527,.195])
    nums = fig.add_axes([.730,.115,.245,.195])
    label(fig,"a","Held-out status",.024,.931)
    label(fig,"b","Error in each stratum",.626,.931)
    label(fig,"c","Locked versus uniform policies",.024,.351)
    groups = list(range(len(data)))
    guides(ax_a,groups); guides(ax_b,groups)
    for i,s in enumerate(data):
        left=0
        for status in ORDER:
            n=s["outcomes"][status]
            if n==0:
                continue
            col,mark,fill,lw=COLORS[status]
            ax_a.scatter(np.arange(left+1,left+n+1),[i]*n,marker=mark,s=17 if status!="Harmful" else 20,
                         facecolors=fill,edgecolors=col,linewidths=lw,zorder=3)
            left+=n
        assert left==30
    ax_a.set(xlim=(.2,30.8),ylim=(6.52,-.52),yticks=groups,yticklabels=[s["stratum"] for s in data],
             xticks=[5,10,15,20,25,30],xlabel="Trials within stratum")
    ax_a.tick_params(axis="y",pad=6)
    for i,s in enumerate(data):
        x0,x1=s["retained_mse"],s["locked_mse"]
        line=TEAL if x1 < x0 else RUST if x1>x0 else SLATE
        ax_b.plot([x0,x1],[i-.135,i+.135],lw=1.05,color=line,alpha=.81,solid_capstyle="round",zorder=2)
        ax_b.scatter(x0,i-.135,s=25,facecolor="white",edgecolor=SLATE,marker="o",linewidths=.95,zorder=3)
        ax_b.scatter(x1,i+.135,s=22,facecolor=BLUE,edgecolor=BLUE,marker="D",linewidths=.5,zorder=4)
    maxrisk=max(max(s["retained_mse"],s["locked_mse"]) for s in data)
    minrisk=min(min(s["retained_mse"],s["locked_mse"]) for s in data)
    ax_b.set(xscale="log", xlim=(min(.034,minrisk*.87),max(5.25,maxrisk*1.16)), xlabel="Mean test MSE (log scale)")
    ax_b.set_xticks([.05,.1,.3,1,3,5],["0.05","0.1","0.3","1","3","5"])
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.tick_params(axis="y",labelleft=False)
    ax_b.grid(axis="x",color=GRID,lw=.57)

    handles=[]
    for text in ORDER:
        col,mark,fill,lw=COLORS[text]
        handles.append(Line2D([0],[0],color=col,linestyle="",marker=mark,markerfacecolor=fill,
                              markeredgewidth=lw,markersize=4.8,label=text))
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.299,.410),ncol=4,frameon=False,
               borderaxespad=0,columnspacing=1.04,handletextpad=.31,handlelength=.75)
    fig.legend(handles=[Line2D([0],[0],color=SLATE,linestyle="",marker="o",markerfacecolor="white",markersize=5,label="Baseline"),
                        Line2D([0],[0],color=BLUE,linestyle="",marker="D",markeredgewidth=.45,markersize=4.6,label="Locked policy")],
               loc="center",bbox_to_anchor=(.803,.410),ncol=2,frameon=False,
               borderaxespad=0,columnspacing=1.13,handletextpad=.35,handlelength=.8)
    fig.add_artist(Line2D([.024,.976],[.385,.385],color=GRID,lw=.7,transform=fig.transFigure))

    indices=list(range(len(primary)))
    guides(ax_c,indices)
    ax_c.grid(axis="x",color=GRID,lw=.57)
    ax_c.axvline(0,color=SLATE,lw=.73,ls=(0,(3,2)),zorder=1)
    for i,r in enumerate(primary):
        lo,hi=r["ci"]
        ax_c.errorbar(r["gain"],i,xerr=[[r["gain"]-lo],[hi-r["gain"]]],fmt="D",color=TEAL,
                      lw=1.2,capsize=2.3,ms=4.2,mec="white",mew=.46,zorder=3)
    ax_c.set(xlim=(-.065,3.13),ylim=(3.53,-.53),xticks=[0,1,2,3],
             xlabel="Uniform minus locked MSE",yticks=indices,
             yticklabels=[z["policy"].capitalize() for z in primary])
    ax_c.tick_params(axis="y",pad=6)
    nums.set(xlim=(0,1),ylim=ax_c.get_ylim())
    nums.set_axis_off()
    guides(nums,indices)
    nums.text(.063,1.035,"Mean [95% CI]",color=SLATE,fontsize=8.05,fontweight="bold",transform=nums.transAxes)
    for i,r in enumerate(primary):
        lo,hi=r["ci"]
        nums.text(.063,i,f"{r['gain']:.3f} [{lo:.3f}, {hi:.3f}]",va="center",ha="left",fontsize=8.1)
    checked_layout(fig)
    fig.savefig(FIG/"Figure_2.svg",format="svg",facecolor="white")
    fig.savefig(FIG/"Figure_2.pdf",format="pdf",facecolor="white")
    fig.savefig(FIG/"Figure_2.png",format="png",dpi=600,facecolor="white")
    plt.close(fig)
    print("Rendered Figure 2 based on the original 210 trials and 4 archived intervals.")


if __name__=="__main__":
    main()
