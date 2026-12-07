# Matched-intervention evaluation

Code, protocols, and scored records for evaluating interventions on sequential predictors under a declared prediction clock and information permissions. The procedure compares candidates on matched validation blocks, freezes a choice, and verifies it on held-out blocks. It is an evaluation protocol, not a new recurrent architecture or a general-purpose fault classifier.

Release series: **v1.0.0**. Authors: **Yifei Long and Tingxuan Zhou**. See [citation metadata](CITATION.cff) and [licensing](LICENSING.md).

## Verify the recorded results

Run from the bundle root with Python 3.10 or newer. This check uses only the standard library, writes no score files, and does not need network access, a GPU, raw third-party datasets, or weights.

```sh
python -B verify_release.py
```

It checks file hashes, reconstructs the paired same-candidate-set comparison, replays the recorded routing decisions, and recomputes the reported state and readout aggregates from the scoring ledgers. It does not refit networks or reconstruct the raw predictions. The full experimental protocol was frozen locally before the four core experiments; this does not constitute a public preregistration. The same-candidate-set comparison was added retrospectively and is not confirmatory.

| Evidence | Code / protocol | Scored inputs |
| --- | --- | --- |
| Blind trial suite and same-menu comparator (Tables 1A–B) | [`run_blind.py`](revision_20261130/run_blind.py), [`compare_same_menu.py`](analysis/compare_same_menu.py), [retrospective plan](analysis/analysis_plan.md) | [`results/blind`](revision_20261130/results/blind), [trial-level comparison](analysis/results/same_menu_trials.csv) |
| Measured-demand replay with simulated routing (Fig. 4) | [`run_route.py`](revision_20261130/run_route.py), [`make_abilene_graph.py`](make_abilene_graph.py) | [`results/route`](revision_20261130/results/route), including fit seeds, chronological weeks, validation and held-out day losses |
| State initialization and target-flip controls (Fig. 5, Tables S4–S6) | [`run_state.py`](revision_20261130/run_state.py), [`run_controlled.py`](revision_20261127/run_controlled.py) | [`results/state`](revision_20261130/results/state), plus [paired post-shift trajectory NMSE](records/legacy_state) for the four earlier architectures |
| Delayed-label scalar readout comparisons (Fig. 6, Table S8) | [`run_readout.py`](revision_20261130/run_readout.py), [frozen-backbone protocol](protocol/online_feedback_control_v001.md) | [`results/readout`](revision_20261130/results/readout), including the validation grid and score arrays per fit and trajectory |
| Earlier control experiments | [`revision_20261127`](revision_20261127) | [Reported aggregate scores](revision_20261127/results/summaries); original stream observations and row-level predictions are not included |

Read the [matched-intervention protocol](revision_20261130/protocol.md) for the validation threshold, temporal/resource permissions, split construction, resampling levels, and the distinction between applying an intervention and identifying a unique cause. The validation receipts and core result JSON files are byte-exact. The older state records are a projection that retains the paired fit seed, trajectory, shift, policy, and post-shift NMSE. Git line-ending conversion is disabled to preserve file hashes.

The comparison script can also regenerate the CSV and summary into a new directory:

```sh
python analysis/compare_same_menu.py --source revision_20261130/results/blind --out local-rerun-same-menu
```

## Rerun experiments in a disposable copy

Use a separate copy of this tree because the runners write into their respective `results` directories. Keep the relative paths between the experiment revisions and `src`. The [recorded environment](revision_20261130/environment_lock.json) lists the original CPython and package versions and CPU thread settings; installed dependencies are not part of this release. Source-regenerated results can depend on numerical-library versions or platform. The saved score verification above is independent of those packages.

- **Synthetic trials and GRU initialization:** start with `python revision_20261130/run_blind.py` or `python revision_20261130/run_state.py --system decay` (also `--system cubic`). The fresh state runs can train from generated data without pretrained weights. `--score-only` needs the matching locally retained checkpoints.
- **Abilene:** obtain the [SNDlib Abilene five-minute traffic matrices](https://sndlib.put.poznan.pl/dynamic/) and the [source topology text](https://www.cs.utexas.edu/~yzhang/research/AbileneTM/topo-2003-04-10.txt) separately. Match the archive filename and digest in [`results/route/summary.json`](revision_20261130/results/route/summary.json) and `run_traffic_trace.py`. Run `python make_abilene_graph.py PATH_TO_TOPOLOGY`, then `python revision_20261130/run_route.py --archive PATH_TO_ARCHIVE`. This is a replay of measured demand with simulated physical cuts, not an operational outage record.
- **Delayed readout:** `python revision_20261130/run_readout.py` expects the original frozen GRU checkpoints under `results/online_feedback_control_v001/test/checkpoints`, verified by the saved training ledger and receipt hashes. The original training source is provided separately under `src/online_feedback_control.py`. This package does **not** contain the archived weights and does not promise a byte-identical checkpoint reconstruction across software stacks. The scored readout results can be checked without any weights.
- **Figures:** `python revision_20261130/plot_figures.py` regenerates the statistical plots from the archived scores. Explanatory diagrams and the manuscript are not distributed here.

## Scope and citation

The repository is intended to make the reported comparisons checkable without distributing the article, third-party data, model checkpoints, or submission materials. The scored inputs are not substitutes for the originating datasets. Cite the exact release or a full Git commit permalink rather than a moving branch. This is not the October 2026 deposit and does not reuse its DOI.
