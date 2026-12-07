# Matched-intervention evaluation · v2.0.0

Yifei Long and Tingxuan Zhou. Reproduction materials for *Matched intervention evaluation for recurrent predictors under distribution shift*. This tag is self-contained for **verification of reported contrasts**: it does not require fetching an older tag, model weights, a manuscript supplement or a second repository. The publisher's Supplementary File S2 is a portable copy of the same files. It contains neither a manuscript nor third-party raw data. Cite the Git version and [citation metadata](CITATION.cff).

## Verify before regenerating

Run from the root with Python 3.10+ and no third-party packages:

~~~sh
python -B verify_v2.py
~~~

This checks both file manifests and reconstructs the original score comparisons, including blind selection, 720 priority orders, the Abilene units, timestamp and access controls, all ETT choices, both abstentions, residual-target results, historical runtimes and the single LTC trace. To run tests separately use `python -B verify_release.py` (core) or `python -B verify_s2.py` (block comparisons). Some training workflows require separately obtained data or locally retained checkpoints: score reconstruction is not the same as end-to-end retraining. Do not regenerate results inside the sealed tree before checking its hashes.

| Evidence | Files |
|---|---|
| Blind trials, Table 1, Fig. 2, threshold and ordering sensitivity | `revision_20261130/results/blind/`; `extension/recompute.py`, `extension/measurements/`, `plot_source/run_figure2.py` |
| Matched route choices and losses at both clocks; Fig. 4 | `revision_20261130/results/route/`; `extension/measurements/routing.json` |
| State policies, partially reliable cue, 500/1,000-step estimates; Fig. 5, Fig. S1 | `revision_20261127/results/summaries/`; `revision_20261130/results/state/`; `extension/measurements/checkpoint_sensitivity.json` |
| Delayed readout; Fig. 6, Electricity and Gas | `revision_20261130/results/readout/`; `extension/electricity/`; `revision_20261127/results/summaries/` |
| ETTh level, seven-policy comparison and the locked choices | `extension/run_ett.py`; `extension/measurements/ett/` |
| ETTh residual training and the two abstentions (S11a,b) | `extension_delta/protocol.md`, `extension_delta/run_delta.py`, `extension_delta/scores/` |
| Gap ablation, real-stream training time and illustrative LTC trajectory (Fig. S2, S12) | `archive_controls/source/`, `archive_controls/plot_controls.py`; source member hashes in `archive_controls/source/provenance.json` |
| Word table contents without the manuscript | `extension/tables/Table_*.tsv` |

Figures 1 and 3 are explanatory schematics, not measured data. Figures 2, 4–6 and S2 can be redrawn from scores with the source above. `CORE_README.md` describes the earlier fixtures, stream acquisition and the input dependencies of the original protocols. `extension/environment.json` records the environment used for ETT, including CPU/thread settings. The controlled trace/clock experiments and the historical real-stream training-time experiment have distinct budgets and hardware. The four historical clock contrasts use ten training seeds per system; the single LTC trajectory is illustrative, not a replicate.

## Optional regeneration (use a working copy)

Figs. 2, 4–6 and S2: run `python plot_source/run_figure2.py`, `python extension/plot_results.py`, and `python archive_controls/plot_controls.py`, respectively. `python extension/recompute.py` regenerates the retrospective comparison ledgers. For checkpoint replay see the inputs of `extension/check_mechanisms.py`: for example, reported checkpoint means can be checked from per-path losses even without a checkpoint.

For ETT obtain **ETTh1.csv** and **ETTh2.csv** from the [ETDataset authors at the fixed source commit](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small). The runner checks SHA-256 against both original inputs. In a disposable copy, put the CSVs next to `extension/run_ett.py` and run it to recreate the level-model scores; or use the provided level-score receipts to compare the residual runs. From the repository root, with the upstream files in `DATA`:

~~~sh
python extension_delta/run_delta.py --direct-script extension/run_ett.py --raw-dir DATA --direct-scores extension/measurements/ett --out local-rerun/residual-scores --checkpoints local-rerun/checkpoints
~~~

Local checkpoints, not distributed, are written for the fit-then-score workflow. In both scripts only training-prefix data fit the scaler. Each residual fit selects among 200/400/800 updates on tuning data and saves the validation receipt before scoring the last 17 weeks. The new study was designed after observing the earlier level results; it does not change the seven-policy menu. Training seeds on the same record are not independent sites. Historical exact forecasts can require a fresh fit; cross-device byte-for-byte identity is not asserted.

## Attribution and boundaries

Original software is [MIT](LICENSE). Original results and explanatory materials are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [LICENSING.md](LICENSING.md). The historical time-warp, LTC and runtime score sources were created by **Yifei Long** and are attributed separately in their provenance. External data, topology, packages and weights are not relicensed or redistributed. No v2 Zenodo DOI is claimed.
