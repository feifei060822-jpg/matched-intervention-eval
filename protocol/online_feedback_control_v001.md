# Prospective protocol for a causal feedback and online readout update control

Frozen design date: 2026-10-01. This extension does not replace any existing result.

## Question and scope

Can a small causal parameter-updating comparator resolve the exact paired-history target conflict when it receives informative delayed labels, whereas an actual parameter update using only the input history cannot? This is a positive/negative information control, not a proposed adaptation algorithm or a benchmark of Tent, Mamba, or real-world test-time adaptation. No new real dataset is added.

The tested predictors are official ncps CfC and PyTorch GRU with hidden width 16. A pretrained recurrent backbone remains frozen. Only its existing affine scalar readout is updated online. Architecture rankings are outside the scope of this experiment; parameter counts are reported, not asserted to be matched across these two backbones.

## Data, pairing and causal timing

Reuse `generate_audit_trajectory` for the decay and cubic systems. Offline training has 48 fixed positive-rule trajectories of length 80 per system. Validation and formal deployment each have 16 other fixed trajectories of length 140 per system. The scaler is fitted only on offline training inputs. The target is the standardized next-step value z. Each deployment input trajectory is duplicated with targets -z and +z. Its regime stays fixed within that deployment episode; no regime cue is provided.

Training generator seeds are 900000000 + system_offset + i, validation seeds 910000000 + system_offset + i, and test seeds 920000000 + system_offset + i, where system_offset is 0 for decay and 100000 for cubic. Test trajectories are fixed across training seeds. No test outcome is used for tuning.

The model predicts at index t before any new feedback at that index. For label delay d, after predicting at t it receives the target at index t-d+1 if that index is nonnegative. That target can first affect prediction t+1. Thus delay 1 reveals y_t only after its prediction, while delay 5 first reveals y_0 after prediction t=4. Previously recorded backbone features are used to update the readout for the revealed target. There is no look-ahead, no reset at a hidden target-change index, and no pooling of labels between episodes or between paired regimes.

Every deployment episode starts from the same offline-trained parameters and zero recurrent state. Frozen-backbone features can be precomputed for computational efficiency because they never consume labels or online readout parameters. Independent readouts are vectorized across episodes; their gradients are not averaged across episodes.

## Conditions

1. Frozen: no deployment parameter update and no labels.
2. Input-proxy update: after each prediction, one readout SGD step uses the current already-observed standardized input x_t as a proxy target for that step's output. This is a history-only negative control with genuine parameter changes, not a valid surrogate guaranteed to identify the deployment target. It has the same update count and learning rate as delay 1.
3. Label update, delay 1: one readout SGD step for each causally revealed true target.
4. Label update, delay 5: the same rule with five-step feedback delay, a secondary sensitivity control.

SGD minimizes squared error, includes the readout bias, clips each episode's gradient to Euclidean norm 1, and has no momentum or weight decay. The backbone and scaler never update. No parameter/update condition is allowed to read the regime bit. The history-only conditions must produce identical predictions for the two target regimes, apart from numerical tolerance; their paired squared risk must be at least mean(z^2). These are executable invariants, not empirical significance tests.

## Offline training and validation selection

Each offline model uses the original training helper: AdamW, learning rate 0.002, weight decay 0.00001, 500 optimizer steps, batch size 24, gradient clipping 1, and exclusion of the first five sequence positions from the training loss. The positive target rule is the only offline target rule.

Validation training seeds: 3011, 3023, 3037. The common online learning rate is selected from {0.005, 0.02, 0.05, 0.1, 0.2} by the smallest mean final-30-step paired MSE / no-feedback bound for delay-1 label updates, averaged equally over the three seeds, two systems and two architectures. Ties select the smaller rate. This selected rate, source hashes, validation records and formal seed list are frozen before any formal deployment outcome is produced. Other conditions are not used to select the rate. Validation results cannot be reported as formal test results.

Formal training seeds: 4101 through 4120 inclusive (20 seeds), disjoint from all previous formal and validation cohorts. CPU execution with one PyTorch thread is used, following the existing controlled-test execution policy. Actual versions, elapsed time and failures are recorded. Every run retains a checkpoint for the newly trained model.

## Estimands and inferential family

For each training seed, system and architecture, average squared error equally over the 16 fixed trajectories and the two regimes, then divide by the matching mean(z^2) over the same time window. Record whole scored horizon (t=5..139), early (t=5..34), and late (t=110..139); the prespecified primary endpoint is late normalized risk. Also record prediction-pair separation, final readout parameter displacement, update count and stepwise error. All 20 formal seeds are retained unless execution is invalid under the invariants; any invalid run is logged and rerun without changing the design.

Two primary seed-level paired contrasts, averaged equally across the four system/architecture cells, are:

- P1: late normalized risk of delay-1 label updating minus frozen inference.
- P2: late normalized risk of delay-1 label updating minus input-proxy updating.

Use two-sided exact Wilcoxon signed-rank tests, with Holm correction across these two contrasts at alpha 0.05. If exact computation is unavailable because of zeros/ties, report the documented fallback and do not label it exact. Report mean differences and seed-paired 95% percentile bootstrap intervals using 10000 bootstrap draws with seed 20261001. The training seed is the inferential unit, not a time step or a trajectory. These intervals describe fitting instability on the fixed simulated deployment environments; they are not population-level uncertainty across new domains.

Architecture/system cell summaries, horizon summaries, delay-5 results and time curves are descriptive secondary evidence with the same seed-level bootstrap convention. No separate uncorrected cell significance claims are made. No cell or condition is removed because it is unfavorable. This experiment is an independently prespecified extension, not a retroactive enlargement of the previous 40-cell Holm family.

## Success, null results and claims

No required effect size is imposed for inclusion. Label updating is predicted to reduce late risk because persistent-regime labels provide information absent from the input history. This may fail if the selected optimizer/readout is inadequate. Even a positive result establishes only that this simple, causal feedback-based readout update can resolve this particular persistent target conflict. It does not show that arbitrary feedback, unsupervised TTA, a nonlinear changing regime or real deployment is solved. A negative result is retained and discussed as an optimization/representation limitation, without changing the information identity.

## Outputs and integrity

Store validation and test separately under `results/online_feedback_control_v001`. Retain protocol and implementation SHA-256, selected-rate freeze, model checkpoints, per-episode metrics, stepwise seed summaries, training records, primary contrast analysis, figure source data and a machine-readable run report. Existing source data and manuscripts remain unchanged. New journal packages are built only after the formal analysis and causal/information invariants pass.
