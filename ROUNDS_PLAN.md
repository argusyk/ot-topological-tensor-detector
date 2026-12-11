# D2 — improvement rounds (protocol plan, 2026-12-11)

Several rounds of improvement were planned so that the method gives a real result. The aim is to make
the method genuinely better, not to make the numbers look better. Every rule in "Protocol" is binding.

## Diagnosis (from the finished E1–E8)

| Finding | Likely cause | Evidence |
|---|---|---|
| Meta window ≈ constant, no gain over fixed (E2, E8) | (i) only 4 benign shifts in 36 h of training, so in > 99 % of blocks the hypergradient of the next-block loss w.r.t. ŵ is ~0 and the policy converges to an arbitrary constant (ŵ mean 49 ± 28 across seeds); (ii) policy state = loss history only, no change statistic; (iii) outer loss (prediction MSE) is only weakly tied to false alarms | the CUSUM heuristic, which does adapt, has the lowest FPR (0.027 vs 0.050) and the best AUPRC (0.504) in E2, so adaptation itself is useful |
| Two-tier F1 < single-tier (0.589 vs 0.665); stage B recall 0.06 | windows are classified independently; B mimics HMI polling and is only recognisable in context (after A, same campaign) | stage A recall 0.93; campaign detection 0.958 |
| R* = 12 (cap) | J = relerr + λ·Ω: the H1 profile has only 2–5 non-zero bars, Ω grows almost linearly, the λ scale was not calibrated | CORCONDIA 1–2; rank 4 better than R* on test (must NOT be chosen on test) |
| Certificate vacuous | ε in standardised landscape/feature space; one injected record already moves ‖Δa‖∞ by ≈ 0.06 | certified accuracy ≈ 0 for ε ≥ 2·10⁻³ |
| HAI: PCA 0.867 ≫ GRU 0.769 | base scorer is weak (raw MSE over 50+ tags dominated by noisy tags), not the window | — |

## Protocol (binding)

1. **Development data** = seeds 0–2 (all splits; their test periods are now *development* data) and, for HAI,
   train1 (validation = last 10 %) plus test1 (already seen in E8, so it is *development* data from now on).
2. **Final data, untouched until configurations are frozen** = fresh testbed seeds **3–7** (do not generate
   or inspect them before freezing) and, if its download is approved, HAI 23.05 **test2**. Until then
   the final HAI number is reported on test1 with the caveat that it was used during development.
3. Hyper-parameters, thresholds, λ, ranks, horizons: chosen only on validation data (Tier 1: validation
   split + attack-train day; Tier 2: leave-one-campaign-out on the attack-train day). Never on a test period.
4. **Log every variant tried** in `results/ROUNDS_T1.md` or `results/ROUNDS_T2.md` (one per track; variant, hypothesis, data used, metric, decision),
   including the ones that did not work. The paper will report the original O4/O5 components as-is AND the
   refined versions, with the negative results kept.
5. Freeze: before the final run write `results/FROZEN_CONFIG.json` (all settings, code hash). The final run
   evaluates every frozen variant once on seeds 3–7 (+ HAI test2/test1). Paired comparisons with bootstrap
   95 % CIs over seeds/campaigns; no further changes after it.
6. At most 3 rounds: R1 diagnose + first fixes, R2 refine what helped on validation, R3 freeze + final run.
7. A cooperative CPU-sharing wrapper as before (shared mode for development runs, exclusive mode only for latency). No downloads.
8. Do not change the testbed generator for seeds 3–7 except to fix a bug (log it in DEVIATIONS.md).
   Augmentations used for meta-training must be generic (not modelled on R3).

## Track T1 — Tier 1 (meta-learned window) and HAI  [track T1; files: src/tier1.py (new modes
only, keep existing API), new src/tier1_meta.py, experiments/r*_tier1*.py, experiments/r*_hai*.py]

* **T1-diag.** Measure, on development data: hypergradient magnitude ∂L_out/∂ŵ per block (shift vs stationary
  blocks); next-block loss as a function of a fixed w around shifts; an oracle schedule (best w per block in
  hindsight from {10, 25, 50, 100, 200}) for (a) the self-supervised loss and (b) detection AUROC — this
  bounds what any window policy can gain on this testbed.
* **T1-a Episodic meta-training with generic shift augmentation.** Meta-train the policy offline on many
  short episodes cut from the training split, each with randomly injected benign-type shifts (level shift
  ±0.5–3 sd and/or scale ×0.5–2 on a random subset of channels, count-feature rate changes ×0.5–2, persisting
  for a random duration), so that shifts are frequent; then online fine-tuning as before.
* **T1-b Change-aware policy state.** Add CUSUM statistic and short/long loss ratio of the standardised loss
  to the LSTM input (still a function of the loss history, as in O4).
* **T1-c Structured meta-policy ("meta-CUSUM").** Differentiable CUSUM-gated window (soft reset to w_r when
  the statistic exceeds h, growth rate g otherwise; parameters k, h, w_r, g, plus an optional LSTM residual),
  initialised at the heuristic and meta-learned by the same hypergradient. Interpretable; at worst equals
  the heuristic.
* **T1-d False-alarm-aligned outer loss.** Outer objective = next-block loss + μ·mean softplus(score − τ_val)
  on the next block (the stream is assumed mostly normal, as in O4), μ chosen on validation.
* **T1-hai.** Pre-specify ≤ 4 variants, chosen before looking at test results: per-tag error normalisation
  (divide by validation per-tag error) with top-k aggregation for the GRU score; the window as a wrapper
  around the PCA residual (adaptive normalisation of the PCA score, fixed vs meta); best T1 policy. Report
  all on test1 (dev) and test2 (final, if approved). Also report event-level metrics (eTaPR or the existing
  event recall + chance level) next to point-wise ones.

## Track T2 — Tier 2, cascade, risk, certification  [track T2; files: src/tier2.py,
src/pipeline.py, src/risk.py, src/adversarial.py, new src/campaign.py, experiments/r*_t2*.py]

* **T2-rank.** λ (and c) for the O5 rank regulariser chosen by leave-one-campaign-out validation on the
  attack-train day; also a scale-normalised J (relerr/relerr(1) + λ·Ω/Ω(R_max)). Report R*, its temporal
  stability and validation F1 for R*, CORCONDIA and validation-chosen rank. Never choose a rank on test.
* **T2-killchain. Risk-adaptive gating (closes the O2 ↔ detector loop).** Online threat level T(t) updated from
  Tier-2 stage posteriors with exponential decay e^{−βt} (the remedy O2 itself proposes); (a) the Tier-1 gate
  quantile and (b) the Tier-2 decision threshold for later stages are lowered while T(t) is high; (c) an
  HMM-style forward filter over stages (A→B→C→D with skips, transition prior from the ATT&CK ordering, not
  fitted on test). β, horizon and threshold offsets chosen on the attack-train day. Must report: FPR during R2
  maintenance (recon-like benign engineering traffic can trigger escalation), campaigns without stage A,
  per-stage recall (B especially), F1, Tier-2 load.
* **T2-B. Polling-conformance features.** ICS polling is periodic; per-PLC deviation of request counts per
  polling cycle from the template learned with an adaptive window, extra reads off the polling grid,
  inter-arrival irregularity. Generic features, chosen before seeing stage-B test results; ablated.
* **T2-cert. Non-vacuous certificate against injected records.** Subsampling-based certification for sets
  (randomized ablation / PointGuard-style: classify random subsets of m records of a window, majority vote,
  certify against k inserted records from the vote margin; Levine & Feizi, AAAI 2020; Liu, Jia & Gong,
  CVPR 2021 — verify both references and the exact bound before use). Report certified accuracy vs k on a
  subset of test windows, compute cost, and the A2 attack at the same k. Keep the existing Lipschitz result
  as a stated negative result.
* **T2-final.** After T1 freezes its winner: full pipeline on seeds 3–7 with original vs refined
  configurations (paired), latency for the refined cascade (exclusive).

## Expected deliverables
`results/ROUNDS_T1.md`, `results/ROUNDS_T2.md` (all variants), `results/FROZEN_CONFIG.json`, final JSONs `r3_*.json`, figures (EN/UK),
updated DEVIATIONS.md, README (new experiments), extended `make_summary.py`. Short report to the protocol owner
after each round.

## Sealed stress test (added 2026-12-11 after the T2 R1 report)
R1 showed that a feature redesign (polling v2) is being motivated by the R3 failure on development data, and
the selection rule was amended after R1. To keep the final robustness claims honest, the protocol owner has
written a second, **undisclosed** benign change "R4" for the final evaluation only. It is committed by hash:
sha256 `d5b8b093a3ecb0485ca2a5c708d2d3ca2231f9d56847838fa3b49c751e9806d3`. It is disclosed and implemented only
after `FROZEN_CONFIG.json` exists, run as an additional paired run on seeds 3–7, and reported for every frozen
variant and the original baseline. The development tracks must not look for or design against it.
