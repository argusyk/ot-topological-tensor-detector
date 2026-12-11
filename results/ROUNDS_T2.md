# Track T2 — improvement rounds log (Tier 2, cascade, risk, certification)

Protocol: `ROUNDS_PLAN.md`. Development data = seeds 0–2 (all splits). Seeds 3–7 are not generated or inspected
before `FROZEN_CONFIG.json`. **Every setting is chosen on validation only**:
* LOCO = leave-one-campaign-out on the attack-train day (5 folds = 5 campaign slots per seed; HGB trained on the
  normal train windows + the other 4 slots; out-of-fold posteriors on the held-out slot);
* validation day (12 h, normal, incl. one R2 maintenance window), scored by the model trained on all labelled data.
Test-period (days 3–4) numbers of seeds 0–2 are reported as *development* results only and are never used to choose.
All numbers are on the SYNTHETIC testbed.

## Pre-registration (written before any R1 result was seen)

**Selection rule for the cascade (all T2 variants).** Pooled over seeds 0–2 (sum of TP/FP/FN), maximise LOCO
window F1 (attack vs normal) subject to (i) LOCO FPR on attack-train-day normal windows ≤ 0.025 and (ii) FPR on
validation-day windows ≤ 0.025. Ties → simpler variant / fewer Tier-2 windows. The baseline (E3 two-tier:
gate = Tier-1 window score > 90th percentile of validation, Tier-2 = argmax of HGB) is evaluated the same way.

**T2-rank.** Hypothesis: R* = 12 (cap) because J = relerr + λΩ is not scale-calibrated. Variants: original J and
scale-normalised J_n = relerr/relerr(1) + λ·Ω/Ω(R_max); grid λ ∈ {0.01,…,100} (9 values), c ∈ {0.5, 1, 2}.
For each (form, λ, c) the per-seed rank is computed on the normal calibration tensor; (form, λ, c) is chosen by
pooled LOCO two-tier F1. Also reported: CORCONDIA rank and the rank with best pooled LOCO F1 ("validation-chosen").

**T2-B (polling-conformance features).** Hypothesis: stage B (HMI-mimicking reads) is invisible to token
statistics but breaks the periodic polling grid. Six generic features (src/tier2.py `PollingConformance`):
causal per-key template (median gap and MAD of the previous 31 gaps of the same (unit, fc, addr, qty) key);
off-grid requests (gap < 0.75·median on periodic keys, MAD/median < 0.25), off-grid fraction, non-periodic
request rate, timing irregularity, max per-unit off-grid rate, periodic request rate; over the Tier-2 window
support. No source role. Parameters fixed a priori (not tuned). Sanity check done on the attack-train day only
(seed 0): 76 % of stage-B requests are off-grid vs 0.2 % of normal requests on that day and 0.05 % on the
validation day. Variants: full features + polling ("poll"), rate + polling only ("poll_only_extra", diagnostic).

**T2-killchain.** Hypothesis: stage B and gap periods are only recognisable in campaign context; closing the
O2 loop (threat level → gate and threshold) and a left-to-right stage filter raise B recall and two-tier F1.
Variants (src/campaign.py):
* KC-a risk-adaptive gating: T(t) = max(T(t−1)·e^{−Δt/τ}, 1 − p₀(t)) on Tier-2 alarms; while T > 0.5 the gate
  quantile drops from 90 to q_lo. Grid τ ∈ {15, 30, 60, 120} min, q_lo ∈ {0, 50, 80}.
* KC-b = KC-a + lowered Tier-2 threshold for the current-or-later stages while T > 0.5 (alarm if
  Σ_{k≥m} p_k > θ_low, m = last alarmed stage). θ_low ∈ {0.2, 0.35}.
* KC-c kill-chain HMM forward filter (states N, A, B, C, D, G1–G3; ATT&CK ordering with skips; emissions =
  balanced-HGB posteriors^γ, none for ungated windows; gate drops to q_lo while P(campaign active) > 0.5).
  Grid: start rate ε ∈ {1e-3, 1e-2}/min, direct-entry weight r_skip ∈ {0.2, 1}, mean stage dwell
  d_s ∈ {15, 30} min, mean gap dwell d_g ∈ {10, 30} min, γ ∈ {0.5, 1}, alarm θ ∈ {0.3, 0.5, 0.7},
  q_lo ∈ {0, 50}.
Each KC variant is run on the posteriors of the base features and of the base + polling features.
Must report: FPR during R2 maintenance, campaigns without stage A, per-stage recall, F1, Tier-2 load.

**T2-cert.** Verify Levine & Feizi (AAAI 2020) and Liu, Jia & Gong (CVPR 2021) and the exact bound before
implementation (see section "T2-cert" below).

## R1 — log of variants (2026-12-11, `experiments/r1_t2_fit.py`, `r1_t2_analyse.py` → `results/r1_t2.json`)
Pooled over seeds 0–2. LOCO = attack-train day, out-of-fold. "dev test" = development test period (not used for choosing).

### T2-rank
| variant | data | LOCO two-tier F1 | LOCO single-tier F1 | val-day FPR (two-tier) | decision |
|---|---|---|---|---|---|
| original R* (J, λ = 0.1, c = 1) → R = 12, 12, 12 | LOCO | 0.584 | 0.751 | 0.0005 | baseline |
| CORCONDIA rank → 2, 1, 1 | LOCO | 0.557 | 0.752 | 0.0065 | — |
| fixed R = 1 / 2 / 4 / 8 | LOCO | 0.578 / 0.588 / **0.605** / 0.589 | 0.777 / 0.792 / **0.811** / 0.766 | 0.004 / 0.008 / 0.003 / 0.001 | R = 4 = validation-chosen rank |
| O5 J over the (form, λ, c) grid (54 settings) | LOCO | 0.578–0.595 | — | — | chosen by rule: normalised J, λ = 1, c = 1 → R = 1, 1, 3 (F1 0.595) |

Finding: on this data the O5 criterion is a switch, not a selector — for every c and both forms, small λ gives
R = R_max = 12 and λ ≥ 1–3 gives R = 1 (an interior rank appears only at the switching λ, e.g. 3 or 9 for seed 2).
relerr(R) decreases slowly while the topological penalty grows almost linearly (H1 profile has 2–5 non-zero
bars). LOCO F1 is nearly flat in R for the two-tier cascade (0.578–0.605, within seed noise) and peaks at R = 4
for the single tier. **Decision:** the refined configuration uses the validation-chosen R = 4; the O5 criterion
is reported as is (negative result). Temporal stability of the chosen criterion: queued (`--stability`).

### T2-B (polling-conformance features v1) and T2-killchain
Rule as pre-registered (LOCO FPR ≤ 0.025 and val FPR ≤ 0.025).

| features / cascade | params (chosen on LOCO) | LOCO F1 | LOCO FPR | val FPR | LOCO recall A/B/C/D | Tier-2 load | dev test F1 | dev test FPR | dev test recall B |
|---|---|---|---|---|---|---|---|---|---|
| base / E3 cascade (q90, argmax) | — | 0.584 | 0.022 | 0.0005 | .94/.08/.52/.42 | 0.28 | 0.587 | 0.011 | 0.066 |
| base / single tier | — | 0.751 | 0.040 ✗ | 0.001 | — | 1.00 | — | — | — |
| base / KC-a | τ = 60 min, q_lo = 80 | 0.631 | 0.025 | 0.0005 | .94/.15/.57/.49 | 0.32 | 0.633 | 0.013 | 0.157 |
| base / KC-b | (none admissible; best 0.774 at FPR 0.040) | — | — | — | — | — | — | — | — |
| base / KC-c HMM | (none admissible; best 0.725 at FPR 0.036) | — | — | — | — | — | — | — | — |
| poll v1 / E3 cascade | — | 0.603 | 0.021 | 0.002 | .93/.13/.53/.41 | 0.28 | 0.598 | **0.048** | 0.102 |
| poll v1 / KC-a | τ = 120, q_lo = 80 | **0.663** | 0.023 | 0.003 | .93/.24/.59/.48 | 0.33 | 0.613 | **0.095** | 0.246 |
| poll v1 / KC-b, KC-c | (none admissible; best 0.817 / 0.773 at FPR 0.037 / 0.040) | — | — | — | — | — | — | — | — |

R1 choice by the pre-registered rule: poll v1 + KC-a (τ = 120 min, q_lo = 80).
Single-tier LOCO recall of stage B with v1 polling features: 0.37 → 0.74 (seed 0), 0.67 → 0.77 (seed 2).

**What R1 showed.**
1. *The LOCO FPR constraint was mis-specified.* Split of LOCO false positives (pooled): inside campaign spans
   (first stage start … last stage end + 10 min, 721 normal windows) 9.2 % (E3 cascade), 15.4 % (single tier),
   16.6 % (KC-b); outside campaign spans (2 487 windows) 0.16 %, 0.68 %, 0.36 %; in R2 maintenance 0.95 %, 0.95 %,
   1.4 %. The in-span "false positives" are normal-labelled windows (gaps between stages, post-campaign) whose
   kernel support still contains attack records. Every method that opens the gate pays for them, so the 0.025
   bound on the pooled LOCO FPR excluded all KC-b/KC-c configurations and the single tier, although they do not
   raise false alarms in benign operation. F1 already penalises the in-span alarms as FP.
2. *Polling features v1 are not robust to a benign jitter change* (diagnosed on the development test period):
   after R3 (HMI update: period 1.6 s, jitter σ 0.15 s vs 0.03 s) the fraction of off-grid normal requests rises
   0.05 % (val) → 0.67 % and the irregularity feature |g/m − 1| rises 6×; dev-test FPR 0.011 → 0.048 (E3 cascade)
   and 0.095 (KC-a). Validation contains no jitter change, so the LOCO rule could not see it.
3. *Risk-adaptive gating works with the base features*: KC-a raised dev-test F1 0.587 → 0.633 and B recall
   0.066 → 0.157 at FPR 0.011 → 0.013.

### T2-cert (R1)
First run crashed on seed 2 with a memory error (machine shared by 8 jobs); seed 0 (all k) and seed 1
(k = 16, 64) had finished: k = 16 → clean recall 0.50 / 0.36, FPR 0.06 / 0.09, certified recall at r = 50
inserted records 0.31 / 0.27 (vs ≈ 0 for the Lipschitz certificate); k = 64 → certified recall 0.04 / 0.10 at
r = 50; k = 256 → 0 at r = 20 (seed 0). Re-run queued (scripts are now resumable per seed/variant).

## R2 — pre-registration (written before any R2 result)
* **Selection rule R2** (replaces the R1 rule; motivated by R1 finding 1, decided on validation evidence only):
  maximise pooled LOCO F1 subject to (i) validation-day FPR ≤ 0.01 and (ii) LOCO FPR on normal windows
  OUTSIDE campaign spans (first stage start … last stage end + 10 min) ≤ 0.01. Ties → lower Tier-2 load.
  The R1 rule's result is reported next to it.
* **T2-B v2** (`PollingConformance(robust=True)`): off-grid iff g < m − max(0.25 m, 5σ) with σ = 1.4826·MAD of
  the key's own previous 31 gaps, irregularity = mean robust z (capped at 10). Identical to v1 under the training
  jitter (5σ < 0.25 m); a priori constants, not tuned. Attack-train-day check (seed 0): 75 % of stage-B requests
  off-grid (v1 76 %); development-test diagnostic: off-grid normal requests after R3 0.18 % (v1 0.67 %).
  *Caveat logged:* the change was motivated by a failure seen on the development test period.
* **T2-rank → R = 4** (validation-chosen) combined with v2: variant poll2_R4.
* Cascade families and grids unchanged from R1 (E3 cascade, single tier, KC-a, KC-b, KC-c), each on posteriors of
  base (R = 12), R4, poll2 and poll2_R4.

### Export for track T1 (T1-e, requested by the protocol owner) — `results/r2_threat_seed{0,1,2}.npz`
Causal Tier-2 threat level per Tier-1 step (`experiments/r2_t2_threat_export.py`): KC-a definition
T(t) = max(T(t−1)·e^{−Δt/τ}, 1 − p₀) on Tier-2 alarms of gated windows, τ = 60 min; **gate = ORIGINAL Tier-1
(O4 meta) window score** > q90 of validation, q0 (all windows) while T > 0.5 (R2-rule choice for R = 4, KC-a);
Tier-2 = HGB on base features with CP rank 4. `threat_val` = attack-train day from out-of-fold LOCO posteriors;
`threat_devtest` = development test period, model trained on all labelled data. T at step t uses only windows
ending strictly before t (window s usable from step s + 1), decayed in between. Keys: t_step, threat,
t_step_val, threat_val, t_step_devtest, threat_devtest, readme.
Diagnostics (fraction of steps with T > 0.5): attack steps 0.84–0.99 (val) / 0.78–0.97 (dev test); normal steps
> 60 min away from any campaign 0–2 % (val) / 5–11 % (dev test); **normal steps during R2 maintenance 60–80 % (val
day of the attack-train split) / 17–36 % (dev test)** — a single Tier-2 alarm on recon-like engineering traffic
keeps T high for ≈ 40 min (τ ln 2). A window policy that is frozen while T is high will therefore also be frozen
during most maintenance periods.

## R2 — results (2026-12-11, `experiments/r2_t2_fit.py`, `r2_t2_analyse.py` → `results/r2_t2.json`, figure `r2_t2_pareto`)

### Amendment of the selection rule (stated explicitly)
The R1 rule (LOCO FPR on all normal-labelled windows ≤ 0.025 and validation-day FPR ≤ 0.025) was **replaced by
the R2 rule after the R1 results had been seen** (section "R2 — pre-registration"). Reason: a labelling artefact of
the window construction, not a property of any method. A window is labelled by the stage of its END step, but its
kernel support is 3κŵ·10 s (κ = 0.5) and reaches back into the preceding minutes. Normal-labelled windows in the
gaps between and right after campaign stages therefore often contain malicious records. In R1 these windows
produced most of the LOCO "false positives" of every method: FPR inside spans 9–17 %, outside spans 0.2–0.7 %. The
R1 rule thus penalised methods that detect a larger share of each campaign.

**Size of the artefact** (mean ± sd over seeds 0–2; "spans" = first stage start … last stage end + 10 min):

| split | normal-labelled windows inside spans | … of which kernel support contains malicious records | normal-labelled windows outside spans with malicious support | all normal-labelled windows with malicious support |
|---|---|---|---|---|
| attack-train day (LOCO) | 0.227 ± 0.050 | 0.643 ± 0.289 | 0.023 ± 0.036 | 0.171 ± 0.124 |
| development test | 0.241 ± 0.016 | 0.443 ± 0.203 | 0.010 ± 0.017 | 0.114 ± 0.057 |

All methods below are reported under BOTH FPR definitions:
* **(a)** the original definition: all normal-labelled windows;
* **(b)** the new definition: normal-labelled windows outside campaign spans, plus the validation day.

A third, label-independent view is also given: **FPR on windows whose kernel support has no malicious record**
("clean support").

### Selection (validation only): best configuration per feature set × cascade under the R2 rule
LOCO = out-of-fold on the attack-train day, pooled over seeds 0–2; val day = normal validation split (contains
one R2 maintenance period). The R1-rule pick is shown for comparison.

| features / cascade | params (R2 rule) | LOCO F1 | LOCO FPR (a) | LOCO FPR (b) outside spans | val-day FPR | Tier-2 load | R1-rule pick: LOCO F1 |
|---|---|---|---|---|---|---|---|
| base/base | q_hi=90 | 0.584 | 0.0218 | 0.0016 | 0.0005 | 0.28 | 0.584 |
| base/single | q_hi=0 | 0.751 | 0.0399 | 0.0068 | 0.0014 | 1.00 | (none admissible) |
| base/kca | tau=60, q_lo=0 | 0.754 | 0.0374 | 0.0036 | 0.0005 | 0.52 | 0.631 |
| base/kcb | tau=60, q_lo=0, theta_low=0.2 | 0.774 | 0.0402 | 0.0036 | 0.0019 | 0.52 | (none admissible) |
| base/kcc | eps=0.01, r_skip=1.0, d_s=30, d_g=30, gamma=1.0, theta=0.3, q_lo=0 | 0.725 | 0.0358 | 0.0012 | 0.0000 | 0.50 | (none admissible) |
| R4/base | q_hi=90 | 0.605 | 0.0196 | 0.0004 | 0.0028 | 0.28 | 0.605 |
| R4/single | q_hi=0 | 0.811 | 0.0315 | 0.0004 | 0.0028 | 1.00 | (none admissible) |
| R4/kca | tau=60, q_lo=0 | 0.805 | 0.0315 | 0.0004 | 0.0028 | 0.54 | 0.660 |
| R4/kcb | tau=60, q_lo=0, theta_low=0.2 | 0.817 | 0.0337 | 0.0004 | 0.0028 | 0.54 | 0.670 |
| R4/kcc | eps=0.01, r_skip=0.2, d_s=30, d_g=30, gamma=1.0, theta=0.3, q_lo=0 | 0.784 | 0.0330 | 0.0000 | 0.0014 | 0.52 | (none admissible) |
| poll/base | q_hi=90 | 0.603 | 0.0212 | 0.0000 | 0.0023 | 0.28 | 0.603 |
| poll/single | q_hi=0 | 0.794 | 0.0380 | 0.0000 | 0.0037 | 1.00 | (none admissible) |
| poll/kca | tau=120, q_lo=0 | 0.794 | 0.0380 | 0.0000 | 0.0037 | 0.64 | 0.663 |
| poll/kcb | tau=120, q_lo=50, theta_low=0.2 | 0.817 | 0.0365 | 0.0000 | 0.0042 | 0.50 | (none admissible) |
| poll/kcc | eps=0.01, r_skip=1.0, d_s=30, d_g=30, gamma=1.0, theta=0.3, q_lo=0 | 0.773 | 0.0402 | 0.0000 | 0.0028 | 0.53 | (none admissible) |
| poll2/base | q_hi=90 | 0.605 | 0.0215 | 0.0000 | 0.0023 | 0.28 | 0.605 |
| poll2/single | q_hi=0 | 0.800 | 0.0383 | 0.0000 | 0.0037 | 1.00 | (none admissible) |
| poll2/kca | tau=120, q_lo=0 | 0.800 | 0.0383 | 0.0000 | 0.0037 | 0.65 | 0.664 |
| poll2/kcb | tau=120, q_lo=0, theta_low=0.2 | 0.811 | 0.0458 | 0.0000 | 0.0046 | 0.65 | (none admissible) |
| poll2/kcc | eps=0.01, r_skip=1.0, d_s=30, d_g=30, gamma=1.0, theta=0.3, q_lo=0 | 0.778 | 0.0408 | 0.0000 | 0.0032 | 0.53 | (none admissible) |
| poll2_R4/base | q_hi=90 | 0.610 | 0.0159 | 0.0000 | 0.0023 | 0.28 | 0.610 |
| poll2_R4/single | q_hi=0 | 0.833 | 0.0290 | 0.0000 | 0.0037 | 1.00 | (none admissible) |
| poll2_R4/kca | tau=120, q_lo=0 | 0.833 | 0.0290 | 0.0000 | 0.0037 | 0.66 | 0.826 |
| poll2_R4/kcb | tau=120, q_lo=0, theta_low=0.2 | 0.846 | 0.0312 | 0.0000 | 0.0046 | 0.66 | 0.814 |
| poll2_R4/kcc | eps=0.01, r_skip=0.2, d_s=30, d_g=30, gamma=1.0, theta=0.3, q_lo=0 | 0.813 | 0.0305 | 0.0000 | 0.0046 | 0.53 | 0.757 |

Feature-set names: base = E3 features with CP rank R* = 12; R4 = CP rank 4; poll = + polling conformance v1; poll2
= + polling conformance v2; poll2_R4 = rank 4 + v2.

**R2-rule choice: poll2_R4/kcb (tau=120, q_lo=0, theta_low=0.2, q_hi = 90), LOCO F1 =
0.846.** The R1 rule would choose poll2_R4/kca (tau=120, q_lo=50),
LOCO F1 = 0.826.

FPR during R2 maintenance, validation evidence:
* E3 (base/base): LOCO 0.0102, val day 0.0000.
* Chosen configuration: LOCO 0.0085, val day 0.0000.

### Development test (seeds 0–2, never used for choosing): every method, both FPR definitions
Mean ± sd over seeds. Abbreviations:
* "rec X": window recall of stage X;
* "w/o A": window recall on campaigns without stage A (2 such campaigns, both in seed 2);
* "camp.": share of campaigns detected.

| features / cascade | F1 | FPR (a) all normal | FPR (b) outside spans | FPR clean support | FPR R2 maint. | rec A | rec B | rec C | rec D | rec w/o A | camp. | Tier-2 load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base/base | 0.587 ± 0.066 | 0.0108 ± 0.0102 | 0.0012 ± 0.0012 | 0.0025 ± 0.0017 | 0.0069 ± 0.0069 | 0.87 | 0.07 | 0.75 | 0.28 | 0.05 | 0.96 | 0.34 |
| base/single | 0.699 ± 0.070 | 0.0174 ± 0.0155 | 0.0026 ± 0.0002 | 0.0039 ± 0.0027 | 0.0069 ± 0.0069 | 0.87 | 0.32 | 0.79 | 0.44 | 0.32 | 1.00 | 1.00 |
| base/kca | 0.677 ± 0.068 | 0.0171 ± 0.0158 | 0.0022 ± 0.0008 | 0.0035 ± 0.0031 | 0.0069 ± 0.0069 | 0.87 | 0.25 | 0.79 | 0.44 | 0.15 | 0.96 | 0.54 |
| base/kcb | 0.699 ± 0.060 | 0.0217 ± 0.0192 | 0.0026 ± 0.0012 | 0.0040 ± 0.0030 | 0.0206 ± 0.0182 | 0.90 | 0.28 | 0.83 | 0.50 | 0.19 | 0.96 | 0.54 |
| base/kcc | 0.664 ± 0.076 | 0.0194 ± 0.0174 | 0.0014 ± 0.0019 | 0.0029 ± 0.0045 | 0.0069 ± 0.0120 | 0.88 | 0.25 | 0.77 | 0.38 | 0.04 | 0.96 | 0.53 |
| R4/base | 0.640 ± 0.059 | 0.0185 ± 0.0145 | 0.0046 ± 0.0016 | 0.0053 ± 0.0029 | 0.0203 ± 0.0293 | 0.92 | 0.11 | 0.89 | 0.34 | 0.07 | 0.96 | 0.34 |
| R4/single | 0.760 ± 0.067 | 0.0404 ± 0.0387 | 0.0148 ± 0.0143 | 0.0157 ± 0.0144 | 0.0203 ± 0.0293 | 0.92 | 0.47 | 0.93 | 0.58 | 0.50 | 1.00 | 1.00 |
| R4/kca | 0.749 ± 0.069 | 0.0371 ± 0.0342 | 0.0107 ± 0.0088 | 0.0120 ± 0.0092 | 0.0203 ± 0.0293 | 0.92 | 0.42 | 0.93 | 0.58 | 0.36 | 0.96 | 0.60 |
| R4/kcb | 0.759 ± 0.070 | 0.0472 ± 0.0476 | 0.0154 ± 0.0148 | 0.0166 ± 0.0147 | 0.0245 ± 0.0306 | 0.95 | 0.46 | 0.94 | 0.62 | 0.36 | 0.96 | 0.60 |
| R4/kcc | 0.747 ± 0.072 | 0.0364 ± 0.0393 | 0.0060 ± 0.0064 | 0.0050 ± 0.0054 | 0.0143 ± 0.0191 | 0.90 | 0.42 | 0.91 | 0.58 | 0.25 | 0.96 | 0.56 |
| poll/base | 0.598 ± 0.054 | 0.0477 ± 0.0109 | 0.0370 ± 0.0309 | 0.0315 ± 0.0273 | 0.0230 ± 0.0290 | 0.93 | 0.10 | 0.86 | 0.31 | 0.05 | 0.96 | 0.34 |
| poll/single | 0.652 ± 0.066 | 0.1335 ± 0.0680 | 0.1305 ± 0.1132 | 0.1134 ± 0.1013 | 0.0230 ± 0.0290 | 0.94 | 0.44 | 0.90 | 0.50 | 0.20 | 0.96 | 1.00 |
| poll/kca | 0.652 ± 0.064 | 0.1310 ± 0.0667 | 0.1272 ± 0.1118 | 0.1106 ± 0.1003 | 0.0230 ± 0.0290 | 0.94 | 0.44 | 0.90 | 0.50 | 0.15 | 0.96 | 0.77 |
| poll/kcb | 0.654 ± 0.056 | 0.1379 ± 0.0639 | 0.1315 ± 0.1130 | 0.1144 ± 0.1013 | 0.0275 ± 0.0278 | 0.95 | 0.45 | 0.92 | 0.51 | 0.16 | 0.96 | 0.71 |
| poll/kcc | 0.648 ± 0.075 | 0.0999 ± 0.0461 | 0.0883 ± 0.0841 | 0.0758 ± 0.0717 | 0.0185 ± 0.0321 | 0.92 | 0.36 | 0.86 | 0.49 | 0.16 | 0.96 | 0.63 |
| poll2/base | 0.613 ± 0.075 | 0.0095 ± 0.0025 | 0.0033 ± 0.0031 | 0.0032 ± 0.0030 | 0.0206 ± 0.0208 | 0.82 | 0.10 | 0.84 | 0.27 | 0.02 | 0.96 | 0.34 |
| poll2/single | 0.731 ± 0.055 | 0.0220 ± 0.0048 | 0.0080 ± 0.0070 | 0.0085 ± 0.0075 | 0.0206 ± 0.0208 | 0.82 | 0.41 | 0.88 | 0.41 | 0.05 | 1.00 | 1.00 |
| poll2/kca | 0.732 ± 0.060 | 0.0201 ± 0.0032 | 0.0054 ± 0.0048 | 0.0064 ± 0.0056 | 0.0206 ± 0.0208 | 0.82 | 0.41 | 0.88 | 0.41 | 0.02 | 0.96 | 0.68 |
| poll2/kcb | 0.760 ± 0.056 | 0.0243 ± 0.0040 | 0.0054 ± 0.0048 | 0.0066 ± 0.0057 | 0.0252 ± 0.0221 | 0.85 | 0.46 | 0.91 | 0.47 | 0.08 | 0.96 | 0.68 |
| poll2/kcc | 0.706 ± 0.067 | 0.0216 ± 0.0022 | 0.0046 ± 0.0041 | 0.0052 ± 0.0046 | 0.0162 ± 0.0281 | 0.83 | 0.34 | 0.85 | 0.42 | 0.03 | 0.96 | 0.54 |
| poll2_R4/base | 0.618 ± 0.056 | 0.0152 ± 0.0094 | 0.0041 ± 0.0019 | 0.0039 ± 0.0022 | 0.0183 ± 0.0259 | 0.79 | 0.11 | 0.91 | 0.28 | 0.04 | 0.96 | 0.34 |
| poll2_R4/single | 0.746 ± 0.054 | 0.0263 ± 0.0204 | 0.0080 ± 0.0039 | 0.0080 ± 0.0035 | 0.0183 ± 0.0259 | 0.79 | 0.45 | 0.95 | 0.45 | 0.29 | 1.00 | 1.00 |
| poll2_R4/kca | 0.741 ± 0.053 | 0.0257 ± 0.0197 | 0.0076 ± 0.0036 | 0.0077 ± 0.0033 | 0.0183 ± 0.0259 | 0.79 | 0.43 | 0.95 | 0.45 | 0.13 | 0.96 | 0.69 |
| poll2_R4/kcb | 0.761 ± 0.044 | 0.0305 ± 0.0244 | 0.0094 ± 0.0044 | 0.0099 ± 0.0044 | 0.0183 ± 0.0259 | 0.81 | 0.46 | 0.96 | 0.57 | 0.14 | 0.96 | 0.69 |
| poll2_R4/kcc | 0.722 ± 0.082 | 0.0215 ± 0.0128 | 0.0039 ± 0.0014 | 0.0040 ± 0.0017 | 0.0143 ± 0.0191 | 0.79 | 0.36 | 0.93 | 0.45 | 0.14 | 0.96 | 0.56 |

### Accuracy vs Tier-2 load (Pareto view; figure `r2_t2_pareto`): not only the best point
Gate sweep = the E3 cascade with the Tier-1 gate at quantile q of the validation scores (q = 0 is the single tier).
KC-b = the chosen risk-adaptive cascade with q_lo ∈ {0, 50, 80}. Values are means over seeds.

| features | cascade | LOCO F1 | LOCO load | LOCO FPR (b) | dev-test F1 | dev-test load | dev-test FPR (a) | dev-test FPR (b) | dev-test rec B |
|---|---|---|---|---|---|---|---|---|---|
| base | gate q0 | 0.752 | 1.00 | 0.0070 | 0.699 | 1.00 | 0.0174 | 0.0026 | 0.32 |
| base | gate q50 | 0.744 | 0.63 | 0.0047 | 0.692 | 0.88 | 0.0170 | 0.0026 | 0.30 |
| base | gate q70 | 0.678 | 0.46 | 0.0029 | 0.669 | 0.74 | 0.0162 | 0.0024 | 0.25 |
| base | gate q80 | 0.637 | 0.36 | 0.0025 | 0.641 | 0.60 | 0.0133 | 0.0018 | 0.18 |
| base | gate q90 | 0.592 | 0.28 | 0.0015 | 0.587 | 0.34 | 0.0108 | 0.0012 | 0.07 |
| base | gate q95 | 0.567 | 0.23 | 0.0011 | 0.547 | 0.22 | 0.0091 | 0.0010 | 0.01 |
| base | gate q99 | 0.392 | 0.12 | 0.0004 | 0.303 | 0.08 | 0.0059 | 0.0004 | 0.00 |
| base | KC-b q_lo 0 | 0.768 | 0.66 | 0.0093 | 0.713 | 0.66 | 0.0218 | 0.0028 | 0.32 |
| base | KC-b q_lo 50 | 0.762 | 0.50 | 0.0051 | 0.702 | 0.60 | 0.0212 | 0.0028 | 0.29 |
| base | KC-b q_lo 80 | 0.649 | 0.33 | 0.0025 | 0.657 | 0.47 | 0.0171 | 0.0020 | 0.18 |
| poll2_R4 | gate q0 | 0.834 | 1.00 | 0.0000 | 0.746 | 1.00 | 0.0263 | 0.0080 | 0.45 |
| poll2_R4 | gate q50 | 0.826 | 0.63 | 0.0000 | 0.737 | 0.88 | 0.0260 | 0.0080 | 0.43 |
| poll2_R4 | gate q70 | 0.730 | 0.46 | 0.0000 | 0.711 | 0.74 | 0.0251 | 0.0076 | 0.37 |
| poll2_R4 | gate q80 | 0.677 | 0.36 | 0.0000 | 0.680 | 0.60 | 0.0219 | 0.0062 | 0.27 |
| poll2_R4 | gate q90 | 0.613 | 0.28 | 0.0000 | 0.618 | 0.34 | 0.0152 | 0.0041 | 0.11 |
| poll2_R4 | gate q95 | 0.580 | 0.23 | 0.0000 | 0.575 | 0.22 | 0.0120 | 0.0026 | 0.03 |
| poll2_R4 | gate q99 | 0.398 | 0.12 | 0.0000 | 0.286 | 0.08 | 0.0071 | 0.0008 | 0.00 |
| poll2_R4 | KC-b q_lo 0 | 0.848 | 0.66 | 0.0000 | 0.761 | 0.69 | 0.0305 | 0.0094 | 0.46 |
| poll2_R4 | KC-b q_lo 50 | 0.840 | 0.51 | 0.0000 | 0.748 | 0.63 | 0.0304 | 0.0094 | 0.44 |
| poll2_R4 | KC-b q_lo 80 | 0.689 | 0.33 | 0.0000 | 0.693 | 0.48 | 0.0252 | 0.0074 | 0.28 |

### Findings R2
1. **The refined features were chosen on validation, and they generalise to the development test except under the
   unseen HMI update (R3).** Chosen configuration vs E3 on the development test:
   * F1 0.587 → 0.761;
   * stage-B window recall 0.07 → 0.46;
   * stage D 0.28 → 0.57;
   * campaigns detected 0.96 → 0.96.

   False positives rose under every definition:
   * (a) 0.0108 → 0.0305;
   * (b) outside spans 0.0012 → 0.0094;
   * clean support 0.0025 → 0.0099;
   * R2 maintenance 0.0069 → 0.0183.

   On validation, FPR (b) of the chosen configuration is 0.0000 (LOCO) and 0.0046 (val day).

   Diagnostic on the development test (pooled seeds 0–2, alarms on normal windows outside spans):
   * **every one of them falls after the R3 HMI update or inside R2 maintenance; none falls before R3 outside
     maintenance**;
   * E3: 5/3485 post-R3 windows and 1/374 maintenance windows;
   * base single tier: 12/3485 post-R3;
   * R4 single tier: 72/3485 post-R3;
   * poll2_R4 single tier: 38/3485 post-R3;
   * chosen configuration: 45/3485 post-R3 (0.013) and 2/374 maintenance.

   So the CP-rank-4 features are the most sensitive to the R3 regime shift, and v2 polling features halve that
   sensitivity. No validation split contains an HMI update, so the R2 rule could not see this. Following the
   protocol, nothing was changed on this basis. Instead, a pre-registered ablation (`abl_original_rank` = poll2
   features with the original rank R* + the frozen cascade) is added to the final run to measure the effect of the
   rank choice on fresh seeds.
2. **The cascades are a trade-off, not a free gain** (table above, figure `r2_t2_pareto`).
   * Refined features, LOCO: the plain gate sweep loses little accuracy down to q50 (F1 0.826 at load 0.63 vs the
     single tier's 0.834 at 1.00). KC-b matches or exceeds the single tier at lower load: 0.848 at 0.66 (q_lo 0)
     and 0.840 at 0.51 (q_lo 50).
   * Development test: KC-b with q_lo 0 gives 0.761 at load 0.69 vs the single tier's 0.746 at 1.00. FPR (b) is
     0.0094 vs 0.0080.
   * E3's operating point (q90) is far down the curve: F1 0.59–0.62 at load 0.28–0.34.
   * Tier-1 score drift on the test period moves the gate. The same quantile passes more windows on the test period
     than on validation (q50: load 0.88 vs 0.63), so a load target set on validation is not held at test time.
3. **Campaigns without stage A** (2, both in seed 2, development test): risk-adaptive gating helps little here,
   because the threat level starts only with the first Tier-2 alarm. KC-b found 1 of 2 campaigns, with window
   recall 0.14; the single tier found 2 of 2, with recall 0.29 (refined features) and 0.32 (base features); E3 found
   1 of 2, with recall 0.05. This is a stated limitation of the gating, with very few cases behind it.
4. **Polling v1 failed and v2 repaired it; the caveat stays logged.** v2 was motivated by the v1 failure after R3
   on the development test (R1 finding 2). Its constants are fixed a priori (5σ, 0.25 m, 31-gap history, robust-z
   cap 10) and were not tuned on the R3 period. With base features, v1 had FPR (b) 0.037–0.13 on the development
   test; v2 has 0.003–0.008. A sealed benign stress test exists for the final evaluation (ROUNDS_PLAN.md). It was
   neither inspected nor designed against.
5. **KC-c (HMM filter)** has the lowest FPR among the risk-adaptive variants on the development test (poll2_R4: FPR
   (b) 0.0039, maintenance 0.0143). However, its LOCO F1 (0.813) is below KC-b (0.846), so the rule does not
   choose it. It is reported, not chosen.

### T2-cert (R1 job, completed during R2; `results/r1_t2_cert.json`)
PointGuard-style subsampling certificate against r inserted records, three seeds. Settings: N = 1000 Monte-Carlo
subsamples, α = 0.001, every 6th development-test window; base classifier = HGB on token histograms of k records.

| k | clean accuracy | clean recall | clean FPR | cert. recall r = 5 | r = 20 | r = 50 | r = 100 | r = 200 | ms / window |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.779 | 0.391 | 0.091 | 0.352 | 0.339 | 0.287 ± 0.018 | 0.194 | 0.129 | 38 |
| 64 | 0.790 | 0.453 | 0.095 | 0.404 | 0.350 | 0.160 ± 0.159 | 0.079 | 0.000 | 47 |
| 256 | 0.778 | 0.420 | 0.100 | 0.341 | 0.072 | 0.000 | 0.000 | 0.000 | 74 |

Insertion attack A2 at the same r (k = 16): the smoothed classifier's empirical recall stays at 0.40. The two-tier
HGB's recall at r = 50 is 0.44, so in this test the attack does not reduce it. The certified value is a lower bound,
and it holds for the smoothed classifier only.

**Caveat.** The certificate is non-vacuous (≈ 0.29 certified recall at 50 inserted records, against ≈ 0 for the
Lipschitz bound of E6). It certifies a separate, weak detector: clean FPR 9 %, against about 1–3 % for the cascades.
It does not certify the deployed cascade. Frozen for the final run: k = 16 primary, k = 64 and 256 reported.

### Decision R2
* No further variant is clearly warranted on validation evidence. The open issue, FPR after the R3 HMI update, is
  development-test evidence only, and acting on it would violate the protocol. The track is therefore
  **frozen after R2**; a third round is not used.
* Frozen T2 configuration (`results/FROZEN_CONFIG.json`, section "T2", written by `experiments/r2_t2_freeze.py`
  with a SHA-256 hash of the T2 code):
  * features = poll2_R4: rate + CP rank 4 + topology/landscapes + polling conformance v2;
  * cascade = KC-b: τ = 120 min, q_hi = 90, q_lo = 0, θ_low = 0.2, θ_T = 0.5;
  * HGB as in E3.
* Original = E3 (R* from O5, gate q90, argmax).
* Final run (`experiments/r3_t2_final.py`, seeds 3–7, only after T1's freeze and the protocol owner's go):
  * comparisons: original vs refined_t2 (original Tier 1); original vs refined_all (refined Tier 1 from T1's
    frozen winner, if supplied); the single tiers;
  * pre-registered secondary ablations: abl_cascade_only (original features + frozen cascade), abl_features_only
    (refined features + E3 gate), abl_original_rank (poll2 with R* + frozen cascade);
  * gate sweeps for the trade-off; paired bootstrap 95 % CIs over seeds and over campaigns;
  * certificate on seeds 3–7 (`r1_t2_cert.py --seeds 3 4 5 6 7 --go`);
  * exclusive latency of the frozen variants (`r3_t2_latency.py`, development seed 0 models).
* Code check before the freeze: `r3_t2_final.py --dev-check` on seed 0 with a provisional copy of the config. It
  reproduced the R2 development numbers exactly (original F1 0.663, refined 0.811, single tier 0.761 / 0.792 on
  seed 0). `r3_t2_latency.py --dry` ran without error. No seed 3–7 data was generated or read.
* Frozen at 2026-12-11T18:09:56. `results/FROZEN_CONFIG.json` holds only the section "T2" until track T1 adds its own section. Code SHA-256 = 9f95fd4a9d44f5ae… (full hash and per-file hashes are in the file). The final run still waits for T1's freeze and the protocol owner's go: `r3_t2_final.py` and `r1_t2_cert.py` on seeds 3–7 refuse to run without `--go`.

## Addendum — coupling of the refined Tier 1 to the frozen Tier 2 (pre-registration, written before any run)
Context: T1 froze a FIXED window w = 2 steps as its primary refined Tier 1 (`t1r_s<s>.npz`) and the refined O4
a+c (`t1r_o4_s<s>.npz`, ŵ ≈ 10–16). The Tier-2 graph uses σ = κ·ŵ from Tier 1, so with ŵ ≡ 2 the kernel support is
30 s, and windows hold very little traffic. This was never checked on development data. The coupling used for
`refined_all` in the final run is therefore chosen on development data first (protocol owner's request, 2026-12-11).

**Candidates** (the frozen T2 configuration is otherwise unchanged: features = rate + CP rank 4 + topology /
landscapes + polling conformance v2 over the kernel support; CP model fitted on the candidate's own normal-train
graphs, as in the frozen pipeline; HGB as in E3; cascade KC-b τ = 120 min, q_hi = 90, q_lo = 0, θ_low = 0.2;
gate thresholds = quantiles of the candidate's Tier-1 window scores on the validation split):
* **all_fix2**: z_ref and ŵ_ref from `t1r_s<s>.npz` (fixed w = 2).
* **all_o4r**: z_ref and ŵ_ref from `t1r_o4_s<s>.npz` (a+c).
* **all_mix**: z_ref from `t1r_s<s>.npz` (refined gate score); ŵ = the original O4-meta ŵ from `t1_s<s>.npz` (the
  window the frozen T2 was built with), so the Tier-2 graph and posteriors are exactly the frozen ones and only the
  gate score changes.

**Rule** (frozen R2 rule, development seeds 0–2): maximise pooled LOCO F1 (out-of-fold on the attack-train day)
subject to validation-day FPR ≤ 0.01 and LOCO FPR on normal windows outside campaign spans ≤ 0.01; ties → lower
Tier-2 load. If no candidate is admissible, refined_all = all_mix (Tier-2 graph as frozen), reported as a failed
constraint. All three candidates are reported on development data (LOCO, validation day, development test) and
later on the final seeds (selected = `refined_all` in `r3_t2_final.py`; the other two as secondary rows via
`experiments/r3_t2_coupling.py`, paired against `original`).
Code: `experiments/r3_t2_coupling.py` (new; no frozen file is changed — extra graph variants are registered at
run time under their own cache names). Decision written to `FROZEN_CONFIG.json` as the dated addendum
`T2.refined_all_coupling` (merge; the T1 section and the frozen T2 fields are untouched).

### Addendum — technical failure in the frozen CP calibration, and the failure policy (2026-12-11)
**What failed.** Dev check, candidate all_o4r on development seed 2: `build_variant → tier2.select_rank →
corcondia` stopped with "SVD did not converge".

**Cause.** The normal-train calibration tensor of the a+c window (2800 × 53 × 8) has all-zero slices: **26 of the
53 tokens and 3 of the 8 time slices never occur**. With SVD initialisation, the frozen NN-HALS fit (`tier2.fit_cp`)
then returns NaN factors for ranks 8–12. Ranks 1–7 are finite, including the frozen rank 4. With
init = "random", ranks 8 and 12 are finite (relerr 0.0054 and 0.0014).

Short or erratic windows cause this. A kernel support of a few tens of seconds, or a window that jumps between about
10 and 140 steps, leaves many token types and some time slices empty in the normal-train graphs. So the CP
calibration of Tier 2 assumes windows long enough to populate the token × time tensor. Paper §3 should state this
assumption.

**Policy** (approved by the protocol owner as a failure-handling rule, not a tuned choice; written to
`FROZEN_CONFIG.json` as `T2.technical_failure_policy` BEFORE any final-seed result existed):
* Any non-finite CP fit is refitted once with init = "random" and the same seed.
* If the refit is still non-finite, the run stops.
* Finite fits are returned unchanged.

Code: `experiments/t2_cp_guard.py`, installed at run time; no frozen file was changed. It is used:
* by `experiments/r3_t2_coupling.py` (dev check and supplementary rows);
* for the frozen `r3_t2_final.py`, through the wrapper `experiments/r3_t2_final_guarded.py`;
* for every variant, the original pipeline included.

Every refit is logged with seed, candidate or graph variant, stage, rank and zero-slice counts.

**Dev check under the policy.** The guard is applied uniformly, to all candidates and seeds. The cached builds made
before it existed are unaffected: every CP fit of both rank selections (ranks 1–12) in the cached features is
finite. This covers meta, cpl_fix2 and cpl_o4r on seeds 0–1, and meta and cpl_fix2 on seed 2, so the guard would
not have fired there and those results are identical (check: `results/cache/r3cpl_guard_retro_check.json`). all_mix
reproduces the frozen poll2_R4 posteriors exactly (max |diff| = 0). The only build that needs the guard is cpl_o4r on
seed 2; its refits are listed below once run.

### Addendum — coupling selection on development data (`results/r3_t2_coupling_dev.json`)
Guarded refits in the dev check: 10, all for all_o4r on seed 2. These are ranks 8–12 in both rank selections (the build and the extension of the features), refitted on the same 2800 × 53 × 8 calibration tensor (zero slices 0 / 26 / 3). They are fits of the calibration tensor, not of single windows. All were finite after the refit. The frozen rank 4 was never refitted. There were 0 refits for every other candidate and seed.

| candidate | mean ŵ (test) | LOCO F1 | LOCO FPR (a) | LOCO FPR (b) outside spans | val-day FPR | LOCO load | admissible |
|---|---|---|---|---|---|---|---|
| all_fix2 | 2.0 | 0.935 | 0.0053 | 0.0008 | 0.0014 | 0.69 | True |
| all_o4r | 10.8 | 0.915 | 0.0106 | 0.0004 | 0.0023 | 0.68 | True |
| all_mix | 49.0 | 0.846 | 0.0312 | 0.0000 | 0.0046 | 0.67 | True |

Development test, frozen KC-b cascade (mean ± sd over seeds 0–2; reported, not used for choosing). "post-R3" = FPR on normal windows outside spans after the HMI update.

| candidate | F1 | FPR (a) | FPR (b) outside spans | FPR clean support | FPR R2 maint. | FPR post-R3 | FPR pre-R3 | rec A | rec B | rec C | rec D | camp. | load | single-tier F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all_fix2 | 0.846 ± 0.055 | 0.0142 ± 0.0084 | 0.0109 ± 0.0080 | 0.0122 ± 0.0086 | 0.0151 ± 0.0071 | 0.0137 ± 0.0110 | 0.0021 ± 0.0036 | 0.97 | 0.63 | 0.84 | 0.72 | 1.00 | 0.84 | 0.843 |
| all_o4r | 0.768 ± 0.124 | 0.0780 ± 0.1159 | 0.0709 ± 0.1147 | 0.0732 ± 0.1176 | 0.0329 ± 0.0247 | 0.0957 ± 0.1567 | 0.0052 ± 0.0053 | 0.91 | 0.59 | 0.95 | 0.67 | 0.96 | 0.81 | 0.762 |
| all_mix | 0.763 ± 0.043 | 0.0307 ± 0.0243 | 0.0094 ± 0.0041 | 0.0099 ± 0.0042 | 0.0183 ± 0.0259 | 0.0123 ± 0.0060 | 0.0008 ± 0.0014 | 0.81 | 0.47 | 0.96 | 0.57 | 0.96 | 0.78 | 0.746 |
| (ref.) original E3 | 0.587 ± 0.066 | 0.0108 ± 0.0102 | 0.0012 ± 0.0012 | | | | | | 0.07 | | | | 0.34 | |
| (ref.) refined_t2 | 0.761 ± 0.044 | 0.0305 ± 0.0244 | 0.0094 ± 0.0044 | | | | | | 0.46 | | | | 0.69 | |

**Selected (frozen R2 rule): all_fix2**: the highest LOCO F1 among three admissible candidates. The addendum `T2.refined_all_coupling` was written 2026-12-11T19:35:14 (merge; the T1 section and the frozen T2 fields are unchanged, which is asserted in code). Final command: `python experiments/r3_t2_final.py --seed <s> --go --t1ref results/cache/t1r_s{seed}.npz`, run through `r3_t2_final_guarded.py`. The secondary rows all_o4r and all_mix come from `r3_t2_coupling.py --final`.

Observations (development data only):
1. The fixed 2-step window gives Tier 2 a 30-s kernel support. Contrary to the concern about too little traffic per window, it raises LOCO F1 from 0.846 (frozen window) to 0.935. This is consistent with (not proof of) a smaller labelling artefact: short windows no longer reach back into the previous stage, and FPR (a) falls from 0.031 to 0.005 on LOCO and from 0.031 to 0.014 on the dev test. Cost: the refined gate passes more windows on the dev test (Tier-2 load 0.84, against 0.69 for refined_t2).
2. FPR (b) on the dev test is 0.0109 for all_fix2 against 0.0094 for all_mix. Post-R3 FPR is 0.0137 and 0.0123. So the R3 sensitivity of the refined T2 remains with the short window too.
3. all_o4r passes on validation but has a dev-test FPR (b) of 0.071 and a post-R3 FPR of 0.096. The a+c window is strongly affected by the unseen R3 regime. Validation could not see this, and the rule did not select it.
4. all_mix (only the gate score changes) reproduces refined_t2 almost exactly: dev-test F1 0.763 against 0.761.


### Final run — technical rerun after a process kill (2026-12-11, about 19:48)
The final run was started at 19:35: seeds 3–6 in two chains, under `r3_t2_final_guarded.py`, with coupling all_fix2.
At about 19:48 the supervising process restarted and killed every job. Seeds 3 and 4 had finished feature
construction and had logged some per-variant rows. No result file had been written, and no aggregate existed.

All partial outputs of the killed runs were deleted:
* for seeds 3 and 4: the feature caches (`t2_s{3,4}_meta*.pkl`, `t2x_s{3,4}_meta.pkl`) and `e3_s{3,4}_preds.npz`;
* so the guard log of the rerun is complete, including every CP fit.

The killed runs' logs were set aside (not part of this repository). The rerun is identical: frozen code,
guard wrapper, all_fix2, seeds 3–7, at most 2 jobs. Order: seeds, then aggregate, then the certificate on seeds 3–7,
then latency (exclusive) last. No setting can change, because everything is frozen. The partial rows already seen in
the logs had no influence on anything.

**Consistency note (written during the final run).** The supplementary re-computation is exact (0.0) for every row
built on the cached original-window features. For refined_all it differs from `r3_t2_final.py` by up to 0.002 in
F1 on seed 3. The cause is that the w = 2 features were built twice, once as `t1ref` by r3_t2_final and once as
`cpl_fix2` by the supplementary script.

The two builds agree exactly in rate, topology, landscapes, polling features and the CP reconstruction errors. The
rank-4 CP loadings differ by ≤ 6·10⁻⁶ (rank 12: ≤ 3·10⁻³). That is floating-point non-determinism of the NN-HALS fit
(multi-threaded BLAS), and it flips a few HGB splits.

So results are reproducible to about ±0.002 F1 when the features are rebuilt. The primary refined_all numbers are
those of `r3_t2_final.py`. Its post-R3 FPR is taken from `r3_t2_alignment.py`, whose unshifted ("frozen") pass
reuses the r3_t2_final feature cache and reproduces it exactly.

### Post hoc: causal one-step delay of the Tier-1 streams (sensitivity analysis; DEVIATIONS T2-7)
Trigger: T1's finding T1-19. Tier-1 score k is the error of predicting X[k+1], so it is complete only at the end of step
k+1. The frozen T2 cascade uses it at the end of step k, which is a 10-s lookahead.

Script `experiments/r3_t2_alignment.py`, sha256 `243ce521805f887982ede0077ef8681b20c8faeaa63fff33a0c6326f602a743e`, logged at 22:03:41 before its first run. It:
* re-runs the frozen cascades of the final seeds 3–7 with z'[k] = z[k−1], the first step padded so that it never
  gates;
* uses the frozen thresholds and the cached frozen features and models;
* does not shift the window ŵ. That window is constant for refined_all (all_fix2), so that row is fully causal. For
  rows on the original O4-meta window, only the gate score is shifted.

Single-tier rows do not use the Tier-1 score and are unchanged.

### Final aggregate: technical runner (DEVIATIONS T2-8)
The frozen `r3_t2_final.py --aggregate` stopped with TypeError: `np.isfinite(None)`.
* Cause: seed 5 has no campaign without stage A, so `recall_campaigns_without_A` is null in `r3_t2_s5.json`.
* Fix approved by the protocol owner: `experiments/r3_t2_aggregate_runner.py`, sha256 `161b04105e5885a8cea2e404e267c8015a4f2abc16e3423c21ea75530a74f82c`, logged at
  22:07:36 before its first run.
* What the runner does: it imports the frozen module, maps null → NaN for top-level metric values of the per-seed
  files only (the frozen code's intent is `.get(k, np.nan)`), and calls the frozen `aggregate()`.
* Neutrality check: `--check` (see below).

Result (`results/r3_t2_alignment.json`). The unshifted pass reproduces the frozen final numbers exactly (max |ΔF1| + |ΔFPR| = 0.0e+00). Shifted minus frozen, mean over seeds 3–7, paired bootstrap 95 % CI:

| variant | ΔF1 | ΔFPR (a) | ΔFPR (b) | Δrec A | Δrec B | Δrec C | Δrec D | ΔTier-2 load | Δmean delay (min) |
|---|---|---|---|---|---|---|---|---|---|
| original | +0.0016 [-0.0001, +0.0041] | -0.0003 [-0.0006, +0.0000] | -0.0004 [-0.0011, +0.0000] | +0.000 [+0.000, +0.000] | -0.001 [-0.006, +0.003] | +0.002 [-0.003, +0.009] | +0.012 [+0.000, +0.033] | -0.0018 [-0.0031, -0.0006] | +0.025 [+0.000, +0.075] |
| refined_t2 | +0.0002 [+0.0000, +0.0005] | -0.0001 [-0.0003, +0.0000] | -0.0001 [-0.0003, +0.0000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.0028 [-0.0070, -0.0001] | +0.000 [+0.000, +0.000] |
| abl_cascade_only | -0.0001 [-0.0006, +0.0004] | -0.0002 [-0.0005, +0.0000] | -0.0002 [-0.0006, +0.0000] | +0.000 [+0.000, +0.000] | -0.001 [-0.002, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.0026 [-0.0045, -0.0012] | +0.025 [+0.000, +0.075] |
| abl_features_only | +0.0009 [+0.0001, +0.0018] | -0.0004 [-0.0010, +0.0001] | -0.0006 [-0.0016, +0.0000] | +0.000 [+0.000, +0.000] | -0.004 [-0.009, +0.001] | +0.005 [-0.001, +0.012] | +0.005 [-0.011, +0.025] | -0.0018 [-0.0031, -0.0006] | +0.000 [+0.000, +0.000] |
| abl_original_rank | -0.0001 [-0.0005, +0.0003] | -0.0001 [-0.0003, +0.0000] | -0.0001 [-0.0004, +0.0000] | +0.000 [+0.000, +0.000] | -0.001 [-0.002, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.0017 [-0.0025, -0.0010] | +0.025 [+0.000, +0.075] |
| refined_all | -0.0003 [-0.0006, +0.0000] | +0.0001 [+0.0000, +0.0003] | +0.0001 [+0.0000, +0.0004] | +0.000 [+0.000, +0.000] | -0.001 [-0.002, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.0018 [-0.0001, +0.0041] | +0.025 [+0.000, +0.075] |

**The deltas are small.** |ΔF1| ≤ 0.002, |ΔFPR| ≤ 0.0006, |Δload| ≤ 0.003, mean detection delay ≤ +0.03 min, and stage recall changes by ≤ 0.005, except Δrec D = +0.012 for the original cascade. The frozen numbers stay primary, and the causal-shift numbers are reported next to them.

**Which T2 arguments assume that Tier-1 score k is available at the end of step k?**
* *Cascade trigger logic.* The window decision at step s uses the Tier-1 window score max z[s−5..s]. Score z[s] needs X[s+1], so the frozen decision for window s can actually be made only at the end of step s+1. That adds 10 s to every Tier-1-gated decision; the threat level of KC-a/b follows the same timing. With the causal shift the decision stays at the end of step s, and the cost is the deltas above. Single-tier decisions do not use the Tier-1 score and are unaffected.
* *Detection delays.* Delays are measured at the window end. Under the frozen alignment they are therefore optimistic by at most 10 s (0.17 min) for gated decisions. The shifted run changes mean delays by ≤ 0.03 min.
* *Threat export for T1 (T1-e).* The statement "T at step t uses only windows ending strictly before t" holds for the Tier-2 data. The gate of window s, however, used z[s], so T(t) for t = s+1 is complete only at the end of step t. This is causal only if T(t) is consumed at the end of step t, not at its start. T1-e was not selected, so no result depends on it.
* *Tier-2 window ŵ.* If ŵ[s] depends on error index s, the Tier-2 graph inherits the same 10-s lookahead. For refined_all ŵ ≡ 2 is constant, so that row is fully causal after the shift. For the O4-meta rows (original, refined_t2) ŵ was not shifted; ŵ changes slowly, but this was not measured.
* *Latency measurement* (`e3_latency.py`, `r3_t2_latency.py`). It measures compute time per step or window, not data availability, so it is unaffected. Under the frozen alignment the end-to-end decision time of a gated window is the compute time plus a 10-s wait for step s+1. With the causal shift there is no wait.
* *Polling-conformance features and the subsampling certificate* do not use Tier-1 scores. Polling features use only previous request gaps. The certificate uses the E3 gate only to select windows for A2.


## R3 — FINAL results, testbed seeds 3–7 (`results/r3_t2.json`, per seed `results/r3_t2_s{3..7}.json`, `results/r3_t2_supp_s{3..7}.json`)
Fresh SYNTHETIC seeds, generated only after the freeze; frozen configurations; test period (48 h, 8 campaigns per seed, includes R2 maintenance and the R3 HMI update). Mean ± sd over 5 seeds. refined_all = coupling all_fix2 (selected on development data); all_o4r / all_mix = the non-selected couplings (secondary). FPR (a) = all normal windows; (b) = normal windows outside campaign spans (+10 min); post-/pre-R3 = (b) split at the HMI update.

| variant | F1 | FPR (a) | FPR (b) | FPR clean support | FPR R2 maint. | FPR post-R3 | FPR pre-R3 | rec A | rec B | rec C | rec D | camp. detected | rec w/o A | Tier-2 load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 0.548 ± 0.076 | 0.0516 ± 0.0859 | 0.0433 ± 0.0840 | 0.0449 ± 0.0865 | 0.0134 ± 0.0160 | 0.0496 ± 0.0933 | 0.0000 ± 0.0000 | 0.69 | 0.11 | 0.78 | 0.24 | 0.97 | 0.36 (n=4) | 0.35 |
| original_single | 0.580 ± 0.110 | 0.1195 ± 0.1353 | 0.1121 ± 0.1365 | 0.1128 ± 0.1371 | 0.0134 ± 0.0160 | 0.1398 ± 0.1668 | 0.0000 ± 0.0000 | 0.69 | 0.34 | 0.80 | 0.40 | 1.00 | 0.45 (n=4) | 1.00 |
| refined_t2 | 0.728 ± 0.063 | 0.0338 ± 0.0162 | 0.0124 ± 0.0138 | 0.0141 ± 0.0137 | 0.0132 ± 0.0127 | 0.0150 ± 0.0162 | 0.0000 ± 0.0000 | 0.83 | 0.48 | 0.83 | 0.25 | 1.00 | 0.55 (n=4) | 0.69 |
| refined_t2_single | 0.720 ± 0.076 | 0.0303 ± 0.0133 | 0.0116 ± 0.0114 | 0.0135 ± 0.0117 | 0.0115 ± 0.0127 | 0.0141 ± 0.0131 | 0.0000 ± 0.0000 | 0.80 | 0.48 | 0.81 | 0.22 | 1.00 | 0.58 (n=4) | 1.00 |
| refined_all | 0.776 ± 0.040 | 0.0170 ± 0.0077 | 0.0076 ± 0.0052 | 0.0161 ± 0.0079 | 0.0019 ± 0.0042 | 0.0097 ± 0.0067 | 0.0011 ± 0.0024 | 0.84 | 0.55 | 0.79 | 0.45 | 1.00 | 0.59 (n=4) | 0.79 |
| refined_all_single | 0.779 ± 0.042 | 0.0145 ± 0.0054 | 0.0078 ± 0.0038 | 0.0136 ± 0.0056 | 0.0000 ± 0.0000 | 0.0096 ± 0.0045 | 0.0011 ± 0.0024 | 0.83 | 0.56 | 0.78 | 0.41 | 1.00 | 0.67 (n=4) | 1.00 |
| all_o4r | 0.737 ± 0.044 | 0.0438 ± 0.0277 | 0.0348 ± 0.0312 | 0.0391 ± 0.0285 | 0.1212 ± 0.2211 | 0.0424 ± 0.0359 | 0.0000 ± 0.0000 | 0.80 | 0.51 | 0.86 | 0.37 | 1.00 | 0.55 (n=4) | 0.78 |
| all_o4r_single | 0.737 ± 0.055 | 0.0430 ± 0.0219 | 0.0361 ± 0.0244 | 0.0389 ± 0.0224 | 0.1085 ± 0.2256 | 0.0447 ± 0.0282 | 0.0000 ± 0.0000 | 0.79 | 0.53 | 0.84 | 0.35 | 1.00 | 0.60 (n=4) | 1.00 |
| all_mix | 0.735 ± 0.060 | 0.0339 ± 0.0162 | 0.0125 ± 0.0137 | 0.0142 ± 0.0137 | 0.0132 ± 0.0127 | 0.0152 ± 0.0161 | 0.0000 ± 0.0000 | 0.83 | 0.50 | 0.83 | 0.25 | 1.00 | 0.59 (n=4) | 0.73 |
| all_mix_single | 0.720 ± 0.076 | 0.0303 ± 0.0133 | 0.0116 ± 0.0114 | 0.0135 ± 0.0117 | 0.0115 ± 0.0127 | 0.0141 ± 0.0131 | 0.0000 ± 0.0000 | 0.80 | 0.48 | 0.81 | 0.22 | 1.00 | 0.58 (n=4) | 1.00 |
| abl_cascade_only | 0.584 ± 0.107 | 0.1239 ± 0.1371 | 0.1118 ± 0.1395 | 0.1137 ± 0.1411 | 0.0150 ± 0.0158 | 0.1393 ± 0.1704 | 0.0000 ± 0.0000 | 0.72 | 0.33 | 0.83 | 0.42 | 0.97 | 0.44 (n=4) | 0.72 |
| abl_features_only | 0.603 ± 0.088 | 0.0159 ± 0.0109 | 0.0063 ± 0.0088 | 0.0070 ± 0.0096 | 0.0115 ± 0.0127 | 0.0073 ± 0.0098 | 0.0000 ± 0.0000 | 0.80 | 0.14 | 0.77 | 0.16 | 1.00 | 0.37 (n=4) | 0.35 |
| abl_original_rank | 0.677 ± 0.120 | 0.0351 ± 0.0206 | 0.0153 ± 0.0132 | 0.0190 ± 0.0179 | 0.0089 ± 0.0129 | 0.0197 ± 0.0174 | 0.0000 ± 0.0000 | 0.69 | 0.38 | 0.83 | 0.41 | 0.97 | 0.43 (n=4) | 0.67 |

**Paired differences, bootstrap 95 % CIs** (over seeds for window metrics, n = 5; over campaigns for detection / delay). Positive = second variant higher.

| comparison | ΔF1 | ΔFPR (a) | ΔFPR (b) | Δrec B | Δrec D | Δload | Δcampaign detected (campaigns) | Δdelay min (campaigns detected by both) |
|---|---|---|---|---|---|---|---|---|
| refined_t2_vs_original | +0.179 [+0.133, +0.225] | -0.0178 [-0.0886, +0.0273] | -0.0310 [-0.0979, +0.0104] | +0.37 [+0.32, +0.42] | +0.00 [-0.08, +0.08] | +0.33 [+0.30, +0.38] | +0.03 [+0.00, +0.07] | -5.0 [-12.2, +1.1] |
| refined_all_vs_original | +0.228 [+0.187, +0.276] | -0.0346 [-0.1151, +0.0095] | -0.0357 [-0.1133, +0.0055] | +0.44 [+0.37, +0.50] | +0.20 [+0.08, +0.33] | +0.44 [+0.34, +0.52] | +0.03 [+0.00, +0.07] | -7.5 [-14.9, -1.8] |
| refined_all_vs_refined_t2 | +0.048 [+0.016, +0.085] | -0.0167 [-0.0335, -0.0000] | -0.0047 [-0.0187, +0.0089] | +0.07 [-0.00, +0.13] | +0.20 [+0.03, +0.38] | +0.10 [+0.02, +0.19] | +0.00 [+0.00, +0.00] | -3.2 [-6.6, -0.6] |
| refined_t2_single_vs_original_single | +0.139 [+0.044, +0.215] | -0.0893 [-0.1963, +0.0100] | -0.1006 [-0.2030, -0.0031] | +0.15 [+0.05, +0.24] | -0.19 [-0.39, -0.02] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -1.0 [-4.8, +3.2] |
| abl_cascade_only_vs_original | +0.036 [-0.021, +0.081] | +0.0723 [+0.0117, +0.1438] | +0.0685 [+0.0062, +0.1482] | +0.22 [+0.10, +0.34] | +0.17 [+0.07, +0.30] | +0.37 [+0.29, +0.47] | +0.00 [+0.00, +0.00] | -0.3 [-0.8, +0.0] |
| abl_features_only_vs_original | +0.054 [+0.014, +0.096] | -0.0356 [-0.1055, +0.0049] | -0.0371 [-0.1054, +0.0013] | +0.03 [+0.01, +0.06] | -0.08 [-0.15, -0.00] | +0.00 [+0.00, +0.00] | +0.03 [+0.00, +0.07] | -5.0 [-12.2, +1.1] |
| refined_t2_vs_abl_original_rank | +0.051 [-0.004, +0.109] | -0.0014 [-0.0189, +0.0124] | -0.0030 [-0.0156, +0.0054] | +0.10 [-0.02, +0.22] | -0.17 [-0.35, -0.01] | +0.01 [-0.04, +0.06] | +0.03 [+0.00, +0.07] | -4.8 [-11.7, +1.1] |
| refined_t2_vs_refined_t2_single | +0.008 [-0.013, +0.029] | +0.0035 [+0.0013, +0.0070] | +0.0008 [-0.0013, +0.0032] | -0.00 [-0.05, +0.04] | +0.03 [+0.01, +0.06] | -0.31 [-0.43, -0.19] | +0.00 [+0.00, +0.00] | +1.9 [+0.2, +4.0] |

Supplementary paired differences (post-R3 FPR and the secondary couplings; over seeds):

| comparison | ΔF1 | ΔFPR (b) | ΔFPR post-R3 | ΔFPR pre-R3 | ΔFPR R2 maint. |
|---|---|---|---|---|---|
| refined_all_vs_original | +0.229 [+0.188, +0.277] | -0.0359 [-0.1125, +0.0045] | -0.0402 [-0.1256, +0.0055] | +0.0011 [+0.0000, +0.0033] | -0.0115 [-0.0214, -0.0017] |
| refined_all_vs_refined_t2 | +0.049 [+0.016, +0.088] | -0.0049 [-0.0183, +0.0084] | -0.0056 [-0.0219, +0.0107] | +0.0011 [+0.0000, +0.0033] | -0.0113 [-0.0193, -0.0033] |
| refined_t2_vs_original | +0.179 [+0.133, +0.225] | -0.0310 [-0.0979, +0.0104] | -0.0346 [-0.1094, +0.0132] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0056, +0.0050] |
| all_mix_vs_original | +0.187 [+0.135, +0.234] | -0.0308 [-0.0978, +0.0106] | -0.0344 [-0.1092, +0.0134] | +0.0000 [+0.0000, +0.0000] | -0.0002 [-0.0056, +0.0050] |
| all_o4r_vs_original | +0.189 [+0.146, +0.226] | -0.0085 [-0.0645, +0.0357] | -0.0072 [-0.0712, +0.0459] | +0.0000 [+0.0000, +0.0000] | +0.1078 [-0.0145, +0.3141] |
| all_mix_vs_refined_t2 | +0.007 [-0.000, +0.017] | +0.0001 [+0.0000, +0.0004] | +0.0002 [+0.0000, +0.0005] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| all_o4r_vs_refined_t2 | +0.009 [-0.036, +0.059] | +0.0224 [+0.0086, +0.0362] | +0.0274 [+0.0114, +0.0434] | +0.0000 [+0.0000, +0.0000] | +0.1080 [-0.0141, +0.3160] |

Accuracy vs Tier-2 load on the final seeds (gate sweep q of the E3 cascade, mean over seeds):

| features / Tier 1 | q0 | q50 | q70 | q80 | q90 | q95 | q99 |
|---|---|---|---|---|---|---|---|
| original | 0.580 @ 1.00 | 0.578 @ 0.90 | 0.575 @ 0.76 | 0.570 @ 0.64 | 0.548 @ 0.35 | 0.471 @ 0.21 | 0.304 @ 0.10 |
| refined_t2 | 0.720 @ 1.00 | 0.716 @ 0.90 | 0.690 @ 0.76 | 0.665 @ 0.64 | 0.603 @ 0.35 | 0.504 @ 0.21 | 0.333 @ 0.10 |
| refined_all | 0.779 @ 1.00 | 0.765 @ 0.89 | 0.734 @ 0.78 | 0.710 @ 0.66 | 0.640 @ 0.40 | 0.552 @ 0.22 | 0.319 @ 0.08 |

**Guarded CP refits in the final run** (technical-failure policy):

* seed 3: r3_t2_final 0 refits {}; supplementary builds 0 {}
* seed 4: r3_t2_final 0 refits {}; supplementary builds 0 {}
* seed 5: r3_t2_final 0 refits {}; supplementary builds 0 {}
* seed 6: r3_t2_final 0 refits {}; supplementary builds 5 {'cpl_o4r': 5}
* seed 7: r3_t2_final 0 refits {}; supplementary builds 0 {}
* consistency of the supplementary re-computation with r3_t2_final (max |ΔF1| + |ΔFPR| over all shared rows): 7.1e-03
(Supplementary rows for refined_all use the rebuilt w = 2 features — see the consistency note; differences ≤ 0.007.)

### Certificate on the final seeds (`results/r3_t2_cert.json`; `r1_t2_cert.py --seeds 3 4 5 6 7 --go`)
PointGuard-style subsampling certificate against r inserted records (frozen settings: N = 1000, α = 0.001, base
classifier = HGB on token histograms of k records). Mean ± sd over seeds 3–7.

| k | clean accuracy | clean recall | clean FPR | cert. recall r = 5 | r = 20 | r = 50 | r = 100 | r = 200 | ms / window |
|---|---|---|---|---|---|---|---|---|---|
| 16 (primary) | 0.694 ± 0.154 | 0.359 ± 0.107 | 0.198 ± 0.201 | 0.318 ± 0.082 | 0.298 ± 0.071 | 0.262 ± 0.053 | 0.192 ± 0.059 | 0.112 ± 0.090 | 26 |
| 64 | 0.739 ± 0.154 | 0.448 ± 0.125 | 0.164 ± 0.186 | 0.398 ± 0.111 | 0.314 ± 0.092 | 0.151 ± 0.127 | 0.059 ± 0.094 | 0.000 | 31 |
| 256 | 0.800 ± 0.093 | 0.461 ± 0.196 | 0.076 ± 0.042 | 0.380 ± 0.171 | 0.067 ± 0.079 | 0.000 | 0.000 | 0.000 | 48 |

A2 insertion attack at the same r (k = 16): the smoothed classifier's empirical recall is 0.35–0.36. On the same
attacked windows, the full E3 two-tier detector (gate + Tier-2 HGB) has a recall of 0.43–0.50, and the recall rises
with r. The inserted records add anomaly, so this attack does not evade the cascade.

**Negative result, stated plainly.** The certificate stays non-vacuous on the fresh seeds: k = 16 certifies a
recall of 0.26 ± 0.05 at 50 inserted records. However, the certified object is a weak detector. Its clean FPR is
0.20 ± 0.20 at k = 16, and 0.35 and 0.48 on seeds 4 and 7, against 0.008–0.034 for the cascades. A detector that
flags a fifth of normal windows is not deployable. The certificate therefore shows that subsampling smoothing gives
non-trivial guarantees against record insertion. It does not certify the deployed cascade.

### Latency of the frozen variants (`results/r3_t2_latency.json`; `r3_t2_latency.py`, EXCLUSIVE, CPU 0.3 % before)
Batch 1, 2 threads, development seed-0 models. The Tier-2 fraction is the final-run mean.

| component | original (E3) | refined (refined_t2) |
|---|---|---|
| Tier 1 per 1-min window | 29.0 ms | 29.0 ms (same Tier 1) |
| polling-template update per window (always on) | – | 0.43 ms |
| Tier 2 per window sent | 40.1 ms | 40.2 ms |
| cascade decision per window | < 0.01 ms | < 0.01 ms |
| fraction of windows sent to Tier 2 (final seeds) | 0.35 | 0.69 |
| **end-to-end per 1-min window** | **43.1 ms** | **57.0 ms** (single tier: 69.6 ms) |

The refined cascade costs about 14 ms more per window than E3, mostly because it sends twice as many windows to
Tier 2. It saves about 13 ms per window against the single tier. Every variant runs far below the 60-s window budget.

Not measured by the frozen script: refined_all. Its Tier-2 graphs use w = 2, which means much less traffic per
window and probably a lower Tier-2 cost. Its Tier-1 cost is the fixed-window encoder of T1, which T1 measures.
These numbers do not include the 10-s data wait implied by the Tier-1 alignment (see the post hoc section).

### Conclusions of track T2 (final seeds 3–7; SYNTHETIC testbed; paired 95 % CIs)
1. **Refined Tier 2 on the original Tier 1 (refined_t2 vs E3).**
   * F1: 0.548 → 0.728, ΔF1 +0.179 [+0.133, +0.225].
   * Stage-B recall: 0.11 → 0.48, Δ +0.37 [+0.32, +0.42].
   * Campaigns detected: 0.97 → 1.00.
   * Detection delay: −5.0 min [−12.2, +1.1].
   * FPR falls on average, but the CIs include 0: (a) 0.052 → 0.034, Δ −0.018 [−0.089, +0.027]; (b) 0.043 → 0.012,
     Δ −0.031 [−0.098, +0.010]. R2-maintenance FPR is unchanged (0.013).
   * Cost: Tier-2 load 0.35 → 0.69, and +14 ms per window.
2. **Refined Tier 1 + refined Tier 2 (refined_all = all_fix2 vs E3).**
   * F1 0.776, ΔF1 +0.228 [+0.187, +0.276].
   * Stage-B recall 0.55; stage-D recall 0.45, Δ +0.20 [+0.08, +0.33].
   * Delay −7.5 min [−14.9, −1.8].
   * R2-maintenance FPR 0.0019, Δ −0.0115 [−0.021, −0.002].
   * FPR (b) 0.0076 ± 0.0052, Δ −0.036 [−0.113, +0.006].
   * Against refined_t2: ΔF1 +0.048 [+0.016, +0.085] and ΔFPR (a) −0.017 [−0.034, −0.000]. The short T1 window
     therefore also helps Tier 2.
   * Tier-2 load is 0.79.
   * FPR (b) is still above 1 % on one seed (seed 5: 0.016).
3. **Two tiers against one tier: a trade-off, not an accuracy gain.**
   * KC-b vs the single tier on the same features: ΔF1 +0.008 [−0.013, +0.029] at −0.31 [−0.43, −0.19] Tier-2
     load. FPR (a) is slightly higher, +0.0035 [+0.0013, +0.0070].
   * refined_all reaches F1 0.776 at load 0.79; its single tier reaches 0.779 at 1.00.
   * The gate sweep shows the E3 operating point (q90, load 0.35–0.40) is well below the accuracy plateau.
4. **Ablations: the parts only work together.**
   * Risk-adaptive gating on the ORIGINAL features does not improve F1 (+0.036 [−0.021, +0.081]) and raises FPR (a)
     by +0.072 [+0.012, +0.144]. With fragile features it re-opens the gate after false alarms.
   * The refined features with the E3 gate give +0.054 [+0.014, +0.096].
   * Both together give +0.179.
   * CP rank 4 against R* (both with polling v2 and KC-b): ΔF1 +0.051 [−0.004, +0.109], ΔFPR (b) −0.003
     [−0.016, +0.005].
5. **R3 (unseen HMI update): the dev-test warning did not hold on fresh seeds.** On development seeds the refined
   features had more post-R3 false alarms than E3. On the final seeds the ORIGINAL pipeline is the fragile one:
   * post-R3 FPR (b): E3 0.050 ± 0.093, refined_t2 0.015 ± 0.016, refined_all 0.010 ± 0.007;
   * E3 on seed 6: 0.22; its single tier on seeds 5 and 6: 0.32;
   * pre-R3 FPR (b) is ≈ 0 for all variants.

   Both directions rest on few seeds. The honest statement is that robustness to an unseen benign regime change is
   seed-dependent for every variant. Validation cannot measure it, because it contains no such change.
6. **Secondary couplings.**
   * all_o4r (a+c window) is worse than all_fix2. F1 is 0.737 and FPR (b) is 0.035. R2-maintenance FPR is 0.12 ±
     0.22, because of one seed.
   * all_mix, where only the gate score changes, ≈ refined_t2 (ΔF1 +0.007).
   * This confirms the development-data choice.
7. **Campaigns without stage A** (4 seeds, n = 4). Window recall: E3 0.36, refined_t2 0.55, refined_all 0.59;
   single tiers 0.45 / 0.58 / 0.67. Campaign detection is 1.00 for every refined variant.
8. **Certificate.** Non-vacuous (certified recall 0.26 at r = 50, k = 16), but the certified detector has a clean FPR
   of 0.20, so it does not certify the deployed cascade (see above).
9. **Technical checks.**
   * 0 guarded CP refits in the frozen final pipelines (all seeds and variants, original included). There were 5
     refits in a secondary build (cpl_o4r, seed 6).
   * The causal-alignment post hoc changes all metrics negligibly.
   * The aggregate needed the null → NaN runner (neutral).

## R4 stress test (sealed benign change; disclosed by the protocol owner 2026-12-11, after the final T2 report)

### Pre-run registration (written 2026-12-11 22:39, before any R4 output of T2 exists)
The protocol owner disclosed the sealed spec `protocol/R4_spec.md` (sha256 d5b8b093…806d3, as committed in ROUNDS_PLAN.md).
Datasets: `data/testbed_s{3..7}_r4.npz` (`src/testbed_r4.py`). T1 has already scored them with its frozen models
(`results/cache/t1_s<seed>_r4.npz`, `t1r_s<seed>_r4.npz`). Only evaluation is done: no frozen choice is changed and
nothing is retrained on new data.

| file | role | sha256 |
|---|---|---|
| `experiments/r4_t2.py` | run wrapper. Runs the frozen `r3_t2_final.py` through the frozen guarded wrapper, with run-time redirection of dataset loading (`testbed_r4.get_dataset(seed, r4=True)`), the Tier-1 inputs (`_r4` streams) and the outputs and caches (`results/r4/`). It checks the frozen and guard code hashes first. | `a77509eac2219a648536ddb339ac8c48903c9cc6e4d4691a295cf6160738358a` |
| `experiments/r4_t2_analyse.py` | paired analysis, standard vs R4. Covers the input / pre-t4 checks, R4-window and overall metrics, which tier fires, polling-feature reaction with block reversion, and the causal-shift version. | `e0daf162f4b75268837f138f97b51b203b0a9cba7e189d584fe7526cda114f91` |
| `experiments/r3_t2_latency_refined_all.py` | post hoc latency of refined_all (run last, exclusive mode) | `77696804841d145ca4c75795085b3f874708406b70259a9e59f51baa80d744dd` |

* **R4 window.** Test windows with step index ≥ t4/STEP − 1 = 36899. Index 36899 is the first whose frozen Tier-1
  score already sees R4 data (the one-step offset, T1-19). This is the same convention as T1's [t4 − 1, end).
* **Code check.** `r4_t2_analyse.py --selftest` was run on seed 3 with the STANDARD data on both sides; no R4 data
  was read. Every delta was exactly 0. The recomputed standard numbers equal `r3_t2_s3.json` (check 0.0) for all
  nine variants.
* **Dry run.** `r4_t2.py --dry` loaded the R4 dataset of seed 3 and checked the redirection; nothing was run.
* **Added post hoc (registered 23:05, while seed 7 was running).** `experiments/r4_t2_polling_diag.py`
  (sha256 `c98b39dba5eb8a6c1a966215d720c280a2e9aa458329f3cb5eb4c8ff679453ae`) is a descriptive diagnostic of the polling templates per PLC after t4. It fits no model. It was
  added after the per-seed logs of seeds 3–6 showed that the polling and CP features react; its purpose is to
  separate the effect of the jitter from that of the historian.

### R4 results (`results/r4_t2.json`; per seed `results/r4/r4_t2_s<seed>.json`; R4 runs `results/r4/r3_t2_s<seed>.json`)

**Verdict: R4 breaks every frozen T2 variant, the cascade included. This is a negative result.**
The target FPR is ≤ 1 %. In the R4 window the measured FPR (b) is:

| variant | R4-window FPR (b) |
|---|---|
| E3 (original) | 0.67 ± 0.32 |
| refined_t2 | 0.11 |
| refined_all | 0.090 |
| refined_all single tier | 0.073 |

All Δ CIs exclude 0. The refinements fail far less badly than E3: refined_all vs E3 is −0.58 [−0.78, −0.21]. They
are still not robust, and their behaviour depends on the seed. Per seed, refined_all has 0.004, 0.25, 0.018, 0.025
and 0.15; E3 has 0.11–0.91 on every seed.

Over the whole test period, F1 falls significantly for every variant:
* E3: −0.085 [−0.138, −0.021];
* refined_t2: −0.144 [−0.181, −0.106];
* refined_all: −0.095 [−0.111, −0.080].

The refined variants also LOSE recall inside the R4 window, because attacks are masked by the changed background:
* refined_t2: stage B 0.52 → 0.15, stage C 0.86 → 0.21;
* refined_all: stage B 0.57 → 0.20, stage C 0.77 → 0.52.

Under R4, refined_t2 misses 2 of the 15 campaigns that start after t4 (delay +17.7 min [+0.2, +47.3]). refined_all
still detects all 15 (delay +4.4 [−0.6, +13.9]). E3's recall and detection rise only because it alarms in about
two thirds of all normal windows.

**Table R4-1. R4 window (step ≥ 36899; normal windows only for FPR). Mean over seeds 3–7: standard → R4, and the paired Δ (R4 − standard) with its 95 % CI.**

| variant | FPR (a) std → R4 | Δ FPR (a) | FPR (b) std → R4 | Δ FPR (b) | maint. FPR std → R4 | Tier-2 load std → R4 |
|---|---|---|---|---|---|---|
| original | 0.0644 → 0.6739 | +0.6095 [+0.3528, +0.8138] | 0.0564 → 0.6657 | +0.6093 [+0.3481, +0.8294] | 0.0535 → 0.1427 | 0.41 → 0.92 |
| original_single | 0.1294 → 0.7245 | +0.5950 [+0.3372, +0.8420] | 0.1213 → 0.7230 | +0.6017 [+0.3317, +0.8685] | 0.0535 → 0.1427 | 1.00 → 1.00 |
| refined_t2 | 0.0405 → 0.1090 | +0.0685 [-0.0207, +0.1565] | 0.0189 → 0.1132 | +0.0943 [+0.0059, +0.1746] | 0.0148 → 0.0667 | 0.75 → 0.96 |
| refined_t2_single | 0.0373 → 0.0862 | +0.0490 [-0.0241, +0.1229] | 0.0186 → 0.0893 | +0.0706 [+0.0033, +0.1380] | 0.0148 → 0.0519 | 1.00 → 1.00 |
| refined_all | 0.0147 → 0.0899 | +0.0752 [+0.0024, +0.1514] | 0.0065 → 0.0904 | +0.0839 [+0.0079, +0.1724] | 0.0074 → 0.1218 | 0.83 → 0.98 |
| refined_all_single | 0.0116 → 0.0727 | +0.0611 [+0.0006, +0.1211] | 0.0070 → 0.0730 | +0.0660 [+0.0023, +0.1345] | 0.0000 → 0.1018 | 1.00 → 1.00 |
| abl_cascade_only | 0.1364 → 0.7289 | +0.5925 [+0.3415, +0.8330] | 0.1238 → 0.7288 | +0.6049 [+0.3381, +0.8692] | 0.0573 → 0.1504 | 0.79 → 0.99 |
| abl_features_only | 0.0185 → 0.0783 | +0.0598 [-0.0066, +0.1284] | 0.0095 → 0.0806 | +0.0712 [+0.0098, +0.1316] | 0.0148 → 0.0519 | 0.41 → 0.92 |
| abl_original_rank | 0.0382 → 0.5696 | +0.5314 [+0.2873, +0.7717] | 0.0205 → 0.5867 | +0.5662 [+0.2890, +0.8282] | 0.0299 → 0.0422 | 0.72 → 0.99 |

**Table R4-2. Whole test period. Mean: standard → R4, and the paired Δ with its 95 % CI.**

| variant | F1 | Δ F1 | FPR (a) | Δ FPR (a) | FPR (b) | Δ FPR (b) | recall A / B / C / D std → R4 |
|---|---|---|---|---|---|---|---|
| original | 0.548 → 0.463 | -0.085 [-0.138, -0.021] | 0.0516 → 0.2724 | +0.2208 [+0.1324, +0.2959] | 0.0433 → 0.2563 | +0.2130 [+0.1229, +0.2919] | 0.69→0.78 / 0.11→0.25 / 0.78→0.83 / 0.24→0.40 |
| original_single | 0.580 → 0.480 | -0.101 [-0.168, -0.036] | 0.1195 → 0.3351 | +0.2156 [+0.1244, +0.3063] | 0.1121 → 0.3216 | +0.2095 [+0.1156, +0.3034] | 0.69→0.78 / 0.34→0.40 / 0.80→0.84 / 0.40→0.53 |
| refined_t2 | 0.728 → 0.584 | -0.144 [-0.181, -0.106] | 0.0338 → 0.0580 | +0.0242 [-0.0076, +0.0546] | 0.0124 → 0.0436 | +0.0312 [+0.0012, +0.0574] | 0.83→0.77 / 0.48→0.38 / 0.83→0.56 / 0.25→0.24 |
| refined_t2_single | 0.720 → 0.577 | -0.142 [-0.172, -0.113] | 0.0303 → 0.0475 | +0.0172 [-0.0087, +0.0432] | 0.0116 → 0.0347 | +0.0231 [+0.0003, +0.0454] | 0.80→0.74 / 0.48→0.36 / 0.81→0.55 / 0.22→0.22 |
| refined_all | 0.776 → 0.681 | -0.095 [-0.111, -0.080] | 0.0170 → 0.0446 | +0.0276 [+0.0009, +0.0560] | 0.0076 → 0.0371 | +0.0295 [+0.0028, +0.0611] | 0.84→0.85 / 0.55→0.42 / 0.79→0.67 / 0.45→0.43 |
| refined_all_single | 0.779 → 0.683 | -0.096 [-0.116, -0.080] | 0.0145 → 0.0368 | +0.0223 [+0.0002, +0.0444] | 0.0078 → 0.0308 | +0.0230 [+0.0007, +0.0475] | 0.83→0.84 / 0.56→0.43 / 0.78→0.66 / 0.41→0.40 |
| abl_cascade_only | 0.584 → 0.483 | -0.102 [-0.172, -0.033] | 0.1239 → 0.3386 | +0.2147 [+0.1264, +0.3030] | 0.1118 → 0.3229 | +0.2111 [+0.1180, +0.3041] | 0.72→0.79 / 0.33→0.39 / 0.83→0.86 / 0.42→0.55 |
| abl_features_only | 0.603 → 0.482 | -0.120 [-0.171, -0.065] | 0.0159 → 0.0371 | +0.0212 [-0.0024, +0.0442] | 0.0063 → 0.0299 | +0.0237 [+0.0020, +0.0436] | 0.80→0.74 / 0.14→0.12 / 0.77→0.54 / 0.16→0.17 |
| abl_original_rank | 0.677 → 0.525 | -0.152 [-0.206, -0.069] | 0.0351 → 0.2284 | +0.1933 [+0.1042, +0.2845] | 0.0153 → 0.2141 | +0.1988 [+0.1057, +0.2960] | 0.69→0.73 / 0.38→0.39 / 0.83→0.82 / 0.41→0.44 |

**Table R4-3. Which tier fires. R4-window FPR (b) when only one tier sees R4.**

| variant | standard | only Tier 1 sees R4 | only Tier 2 sees R4 | both (R4) |
|---|---|---|---|---|
| original | 0.0564 | 0.1168 | 0.1681 | 0.6657 |
| original_single | 0.1213 | 0.1213 | 0.7230 | 0.7230 |
| refined_t2 | 0.0189 | 0.0227 | 0.0938 | 0.1132 |
| refined_t2_single | 0.0186 | 0.0186 | 0.0893 | 0.0893 |
| refined_all | 0.0065 | 0.0080 | 0.0873 | 0.0904 |
| refined_all_single | 0.0070 | 0.0070 | 0.0730 | 0.0730 |
| abl_cascade_only | 0.1238 | 0.1303 | 0.7208 | 0.7288 |
| abl_features_only | 0.0095 | 0.0174 | 0.0092 | 0.0806 |
| abl_original_rank | 0.0205 | 0.0328 | 0.5544 | 0.5867 |

**Table R4-4. Polling-conformance features (v2) in the R4 window.** Normal windows outside spans. Means over seeds.


*Tier-2 window meta*

| feature | train median | train q99.5 | standard mean | R4 mean | share > train q99.5: std → R4 |
|---|---|---|---|---|---|
| offgrid_rate | 0.000 | 0.997 | 0.041 | 0.041 | 0.021 → 0.016 |
| offgrid_frac | 0.000 | 0.013 | 0.000 | 0.001 | 0.016 → 0.014 |
| nonperiodic_rate | 0.000 | 1.674 | 0.077 | 5.325 | 0.007 → 0.998 |
| irregularity_z | 0.617 | 1.028 | 0.878 | 1.040 | 0.154 → 0.518 |
| offgrid_max_unit | 0.000 | 0.586 | 0.022 | 0.026 | 0.018 → 0.016 |
| periodic_rate | 5.602 | 5.605 | 5.773 | 4.826 | 0.951 → 0.009 |

*Tier-2 window t1ref*

| feature | train median | train q99.5 | standard mean | R4 mean | share > train q99.5: std → R4 |
|---|---|---|---|---|---|
| offgrid_rate | 0.000 | 0.000 | 0.008 | 0.007 | 0.003 → 0.004 |
| offgrid_frac | 0.000 | 0.000 | 0.000 | 0.000 | 0.003 → 0.004 |
| nonperiodic_rate | 0.000 | 1.404 | 0.057 | 5.205 | 0.002 → 0.985 |
| irregularity_z | 0.616 | 1.049 | 0.877 | 0.963 | 0.177 → 0.420 |
| offgrid_max_unit | 0.000 | 0.000 | 0.006 | 0.006 | 0.003 → 0.004 |
| periodic_rate | 5.602 | 5.635 | 5.767 | 4.127 | 0.950 → 0.062 |

**Table R4-5. R4-window FPR (b) under R4 when one feature block, or one polling feature, is reverted to its standard value.** Same fitted classifier, R4 Tier-1 scores.

| variant | R4 (none reverted) | rate | cp | topology_landscapes | polling | poll:offgrid_rate | poll:offgrid_frac | poll:nonperiodic_rate | poll:irregularity_z | poll:offgrid_max_unit | poll:periodic_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 0.6657 | 0.6681 | 0.1812 | 0.5817 |  |  |  |  |  |  |  |
| refined_t2 | 0.1132 | 0.1125 | 0.0147 | 0.0807 | 0.2732 | 0.1274 | 0.1100 | 0.1149 | 0.1073 | 0.1179 | 0.2842 |
| refined_t2_single | 0.0893 | 0.0889 | 0.0080 | 0.0653 | 0.2483 | 0.1008 | 0.0857 | 0.0855 | 0.0816 | 0.0872 | 0.2693 |
| refined_all | 0.0904 | 0.0789 | 0.0416 | 0.0782 | 0.0859 | 0.0931 | 0.0915 | 0.0371 | 0.0773 | 0.0907 | 0.1472 |
| refined_all_single | 0.0730 | 0.0642 | 0.0322 | 0.0590 | 0.0637 | 0.0746 | 0.0739 | 0.0337 | 0.0590 | 0.0733 | 0.1193 |

**Table R4-6. Campaigns that start after t4. Detection std → R4 and paired Δ delay over campaigns.**

| variant | n | detected std → R4 | Δ detected | Δ delay [min] |
|---|---|---|---|---|
| original | 15 | 0.93 → 1.00 | +0.07 [+0.00, +0.20] | -1.5 [-3.6, -0.3] |
| original_single | 15 | 1.00 → 1.00 | +0.00 [+0.00, +0.00] | -0.7 [-1.2, -0.2] |
| refined_t2 | 15 | 1.00 → 0.87 | -0.13 [-0.33, +0.00] | +17.7 [+0.2, +47.3] |
| refined_t2_single | 15 | 1.00 → 0.87 | -0.13 [-0.33, +0.00] | +18.5 [+0.2, +49.0] |
| refined_all | 15 | 1.00 → 1.00 | +0.00 [+0.00, +0.00] | +4.4 [-0.6, +13.9] |
| refined_all_single | 15 | 1.00 → 1.00 | +0.00 [+0.00, +0.00] | +5.1 [-0.6, +15.9] |
| abl_cascade_only | 15 | 0.93 → 1.00 | +0.07 [+0.00, +0.20] | -0.7 [-1.2, -0.3] |
| abl_features_only | 15 | 1.00 → 0.87 | -0.13 [-0.33, +0.00] | +17.7 [+0.2, +47.3] |
| abl_original_rank | 15 | 0.93 → 1.00 | +0.07 [+0.00, +0.20] | -1.1 [-3.6, +1.0] |

**Table R4-7. Causal one-step Tier-1 delay (secondary).** Mean over seeds: standard → R4.

| variant | R4-window FPR (b) | Δ [CI] | F1 | R4-window load |
|---|---|---|---|---|
| original | 0.0554 → 0.6683 | +0.6128 [+0.3536, +0.8324] | 0.550 → 0.463 | 0.41 → 0.92 |
| original_single | 0.1213 → 0.7230 | +0.6017 [+0.3317, +0.8685] | 0.580 → 0.480 | 1.00 → 1.00 |
| refined_t2 | 0.0189 → 0.1128 | +0.0939 [+0.0055, +0.1739] | 0.728 → 0.584 | 0.75 → 0.96 |
| refined_t2_single | 0.0186 → 0.0893 | +0.0706 [+0.0033, +0.1380] | 0.720 → 0.577 | 1.00 → 1.00 |
| refined_all | 0.0068 → 0.0904 | +0.0836 [+0.0076, +0.1724] | 0.776 → 0.681 | 0.84 → 0.98 |
| refined_all_single | 0.0070 → 0.0730 | +0.0660 [+0.0023, +0.1345] | 0.779 → 0.683 | 1.00 → 1.00 |
| abl_cascade_only | 0.1235 → 0.7288 | +0.6053 [+0.3388, +0.8696] | 0.584 → 0.482 | 0.79 → 0.99 |
| abl_features_only | 0.0091 → 0.0807 | +0.0715 [+0.0099, +0.1332] | 0.604 → 0.484 | 0.41 → 0.92 |
| abl_original_rank | 0.0202 → 0.5867 | +0.5665 [+0.2894, +0.8282] | 0.677 → 0.525 | 0.72 → 0.99 |

**Table R4-8. Between variants under R4.** Paired over seeds; positive = first variant higher.

| comparison | Δ R4-window FPR (b) | Δ R4-window load | Δ F1 (whole test) | Δ FPR (b) (whole test) |
|---|---|---|---|---|
| refined_t2_vs_original_under_r4 | -0.5525 [-0.7974, -0.2372] | +0.04 [+0.01, +0.08] | +0.121 [+0.066, +0.173] | -0.2127 [-0.3225, -0.0831] |
| refined_all_vs_original_under_r4 | -0.5753 [-0.7825, -0.2149] | +0.06 [+0.03, +0.09] | +0.218 [+0.198, +0.241] | -0.2192 [-0.3327, -0.0715] |
| refined_all_vs_refined_t2_under_r4 | -0.0228 [-0.1416, +0.0892] | +0.02 [+0.00, +0.04] | +0.097 [+0.063, +0.146] | -0.0065 [-0.0479, +0.0327] |
| refined_t2_vs_refined_t2_single_under_r4 | +0.0239 [+0.0028, +0.0482] | -0.04 [-0.06, -0.02] | +0.007 [-0.018, +0.028] | +0.0089 [+0.0008, +0.0195] |
| refined_all_vs_refined_all_single_under_r4 | +0.0174 [+0.0029, +0.0413] | -0.02 [-0.04, -0.00] | -0.002 [-0.009, +0.003] | +0.0064 [+0.0009, +0.0147] |
| original_vs_original_single_under_r4 | -0.0573 [-0.0995, -0.0177] | -0.08 [-0.12, -0.04] | -0.017 [-0.040, +0.023] | -0.0654 [-0.1383, -0.0201] |

**Checks.**

* Recomputed standard vs `r3_t2_s*.json`: max 0.0e+00. Recomputed R4 vs the R4 run's json: max 0.0e+00.
* Inputs, standard vs R4: train / val / attack-train features max |Δ| = 0.00e+00; pre-t4 test features 0.00e+00; Tier-1 scores before index 36899: 0.0e+00; gate thresholds 0.0e+00.
* Pre-t4 outputs: max |Δ class probability| = 0.00e+00; alarm differences before index 36899, summed over seeds and variants: 0.
* CP guard (R4 run): {"3": {"n_refits": 0, "per_graph_variant": {}, "original_pipeline_refit": false}, "4": {"n_refits": 0, "per_graph_variant": {}, "original_pipeline_refit": false}, "5": {"n_refits": 0, "per_graph_variant": {}, "original_pipeline_refit": false}, "6": {"n_refits": 0, "per_graph_variant": {}, "original_pipeline_refit": false}, "7": {"n_refits": 0, "per_graph_variant": {}, "original_pipeline_refit": false}}


**What fires.**

* **Tier 1 opens the gate.** The Tier-2 load in the R4 window rises:
  * E3: 0.41 → 0.92;
  * refined_t2: 0.75 → 0.96;
  * refined_all: 0.83 → 0.98.

  This matches T1's report of a roughly 9× higher Tier-1 FPR.
* **Tier 2 produces the false alarms** (Table R4-3).
  * With standard Tier-1 scores (only Tier 2 sees R4), the R4-window FPR (b) is already 0.087 for refined_all
    (with R4: 0.090) and 0.094 for refined_t2 (0.113).
  * With standard Tier-2 inputs (only Tier 1 sees R4), it stays at 0.008 / 0.023.
  * For E3 both tiers matter: only T1 0.12, only T2 0.17, both 0.67. E3's argmax gate passes the extra Tier-1 alarms
    to a Tier 2 that also fires.
* **Polling-conformance v2 (Tables R4-4 and R4-5).**
  * Diagnostic (`results/r4_t2_polling_diag.json`): after t4, the share of HMI requests on keys the template
    still treats as periodic falls from 0.999 to:
    * 0.55 on PLC 2, which has no historian. This is the jitter ×4 alone: post-R3 polling at 1.6 s with
      σ ≈ 0.6 s puts MAD / median at the 0.25 periodicity limit;
    * 0.27 on PLC 1 and PLC 3, where in addition the historian's FC3 / FC4 requests use the SAME keys as the HMI.
      The key does not contain the source, so these requests split the HMI gaps.
  * The off-grid features therefore do NOT fire: the off-grid share is 0 after t4, because off-grid is only tested on
    periodic keys. The "extra read" signature is not what alarms.
  * What saturates is the non-periodic request rate. It exceeds the normal-train 99.5 % quantile in 99.8 % (meta
    window) and 98.5 % (w = 2 window) of the R4 windows, against 0.7 % / 0.2 % in the standard run. The periodic
    rate falls below its training range.
  * For refined_all, reverting only `nonperiodic_rate` to its standard value lowers the R4-window FPR (b) from 0.090
    to 0.037. Reverting the CP block lowers it to 0.042. Both are drivers.
  * For refined_t2 and for E3, the CP block is the main driver. Reverting it gives 0.015 (refined_t2) and 0.18 (E3).
    The historian adds about 12 requests/min per polled PLC and changes the token tensor.
  * For refined_t2, reverting the whole polling block RAISES the FPR (0.113 → 0.273). The classifier is non-linear
    and the shifted polling values partly offset the CP anomaly, so the attribution does not add up.
* **Mechanism, plainly.** Robust polling templates (v2) were designed so that a benign change in polling JITTER would
  not look like extra reads, and that part holds: off-grid stays silent. However, a jitter large enough to break the
  periodicity test, combined with a second benign poller on the same keys, moves traffic out of the training range of
  the non-periodicity, rate and CP features. No validation data contained such a change.
* **Causal one-step Tier-1 delay (Table R4-7).** Same conclusions; every number is within ±0.003 of the frozen
  alignment.
* **Two tiers vs one under R4.** The KC-b cascade has a slightly HIGHER R4-window FPR (b) than its own single tier:
  +0.024 [+0.003, +0.048] for refined_t2 and +0.017 [+0.003, +0.041] for refined_all. It does this at a lower load.
  For E3 the opposite holds: −0.057 vs E3's single tier.


### POST HOC: latency of refined_all (`results/r3_t2_latency_refined_all.json`; `experiments/r3_t2_latency_refined_all.py`)
This measurement is post hoc; the frozen latency script does not cover refined_all. It follows the procedure of the
frozen script: EXCLUSIVE mode (CPU 0.0 % before), batch 1, 2 threads, development seed 0, 300 windows, and the Tier-2
fraction from the final run. The protocol owner accepted it as is, without a re-run.

| component (ms per 1-min window) | refined_all | refined_t2 (same session) | E3 (same session) |
|---|---|---|---|
| Tier 1 | 28.4 (refined fixed-window encoder, 6 × 4.73 ms, no policy) | 29.0 (O4-meta, e3_latency.json) | 29.0 |
| polling-template update | 0.43 | 0.43 | – |
| Tier 2 per window sent | 39.5 (w = 2 graph) | 41.0 | 40.6 |
| fraction sent to Tier 2 (final run) | 0.79 | 0.69 | 0.35 |
| **end to end** | **60.1** (single tier 68.3) | 57.6 | (43.1 frozen) |

* refined_all costs about 3 ms per window more than refined_t2, because it sends more windows to Tier 2; the
  per-window Tier-2 cost is about the same.
* The cascade saves about 8 ms per window against its own single tier.
* Every variant stays far below the 60-s budget.
* The Tier-1 timing uses the seed-0 pretrained weights; the cost does not depend on the weights. The frozen alignment
  adds a 10-s data wait (see the alignment section).

### POST HOC: feature ablation of refined_all (requested after the independent review; used for NO selection)
Script `experiments/r3_t2_ablation_posthoc.py`, sha256 `0f2fb4b53ab31b4f59b48d6fb4d77bc8039df42a43525cdec162f3b5d6b8e6dc`, logged 2026-12-11 23:21 before it ran.
* **Variants.** refined_all_no_topo drops all persistent-homology and landscape features. refined_all_no_poll drops
  the polling-conformance v2 features.
* **What is retrained.** Only the Tier-2 HGB is refitted on the reduced features, which is what the frozen procedure
  retrains when the feature set changes. Everything else is frozen: CP calibration, rank 4, Tier-1 scores, gate
  thresholds and the KC-b parameters (selected on development seeds 0–2). The cascade is NOT re-tuned for the
  reduced feature sets.
* **Secondary.** The same two ablations are run for refined_t2.
* **A2 insertion attack against refined_all: not run.** The A2 code (`experiments/r1_t2_cert.py`) has no variant
  switch. It attacks the E3 two-tier only: O4-meta window, E3 features, E3 gate. Targeting refined_all would need new
  code, because the polling features and the KC-b threat gate must be recomputed with the inserted records. The
  protocol owner's condition was "no new attack code", so it is skipped.

### POST HOC ablation results (`results/r3_t2_ablation_posthoc.json`)

* The recomputed refined_all and refined_t2 rows equal `r3_t2_s*.json` (max check 0.0e+00).
* Feature counts: full 525, no_topo 20, no_poll 519.
* In the paired Δ column, Δ = ablation − full, with the 95 % CI over seeds. "k/5" counts the seeds where the
  ablation is HIGHER / LOWER than the full model.


*refined_all* (primary)

| metric | refined_all | no_topo | Δ no_topo [CI] (higher/lower k/5) | no_poll | Δ no_poll [CI] (higher/lower k/5) |
|---|---|---|---|---|---|
| F1 | 0.776 | 0.758 | -0.019 [-0.053, +0.005] (2/3) | 0.574 | -0.202 [-0.282, -0.126] (0/5) |
| FPR (a) | 0.0170 | 0.0383 | +0.0213 [+0.0027, +0.0550] (4/0) | 0.2978 | +0.2808 [+0.1085, +0.4551] (5/0) |
| FPR (b) | 0.0076 | 0.0287 | +0.0210 [+0.0017, +0.0558] (4/1) | 0.2915 | +0.2839 [+0.1080, +0.4598] (5/0) |
| clean-support FPR | 0.0161 | 0.0376 | +0.0215 [+0.0028, +0.0554] (4/0) | 0.2972 | +0.2811 [+0.1084, +0.4560] (5/0) |
| post-R3 FPR (b) | 0.0097 | 0.0375 | +0.0278 [+0.0023, +0.0751] (4/1) | 0.3757 | +0.3660 [+0.1431, +0.5889] (5/0) |
| recall A | 0.84 | 0.80 | -0.04 [-0.10, +0.00] (2/3) | 0.88 | +0.04 [+0.00, +0.07] (3/1) |
| recall B | 0.55 | 0.56 | +0.01 [-0.00, +0.03] (4/1) | 0.53 | -0.02 [-0.10, +0.07] (2/3) |
| recall C | 0.79 | 0.79 | +0.00 [-0.01, +0.02] (2/2) | 0.84 | +0.05 [+0.03, +0.08] (5/0) |
| recall D | 0.45 | 0.55 | +0.11 [-0.08, +0.32] (3/2) | 0.57 | +0.12 [+0.04, +0.22] (4/0) |
| Tier-2 load | 0.79 | 0.83 | +0.04 [+0.01, +0.08] (5/0) | 0.90 | +0.11 [+0.06, +0.16] (5/0) |

*refined_t2* (secondary)

| metric | refined_t2 | no_topo | Δ no_topo [CI] (higher/lower k/5) | no_poll | Δ no_poll [CI] (higher/lower k/5) |
|---|---|---|---|---|---|
| F1 | 0.728 | 0.703 | -0.025 [-0.053, +0.003] (2/3) | 0.616 | -0.112 [-0.179, -0.060] (0/5) |
| FPR (a) | 0.0338 | 0.0659 | +0.0321 [+0.0124, +0.0592] (5/0) | 0.1849 | +0.1512 [+0.0646, +0.2604] (5/0) |
| FPR (b) | 0.0124 | 0.0395 | +0.0271 [+0.0125, +0.0437] (5/0) | 0.1674 | +0.1550 [+0.0572, +0.2626] (5/0) |
| clean-support FPR | 0.0141 | 0.0438 | +0.0297 [+0.0135, +0.0486] (5/0) | 0.1725 | +0.1584 [+0.0620, +0.2689] (5/0) |
| post-R3 FPR (b) | 0.0150 | 0.0493 | +0.0343 [+0.0156, +0.0575] (5/0) | 0.2032 | +0.1882 [+0.0774, +0.3019] (5/0) |
| recall A | 0.83 | 0.79 | -0.04 [-0.16, +0.07] (2/2) | 0.89 | +0.07 [+0.03, +0.11] (4/0) |
| recall B | 0.48 | 0.53 | +0.05 [+0.01, +0.08] (4/1) | 0.46 | -0.02 [-0.03, +0.01] (1/4) |
| recall C | 0.83 | 0.80 | -0.03 [-0.07, +0.00] (1/3) | 0.84 | +0.01 [-0.04, +0.05] (3/1) |
| recall D | 0.25 | 0.45 | +0.20 [+0.07, +0.43] (5/0) | 0.51 | +0.27 [+0.07, +0.61] (5/0) |
| Tier-2 load | 0.69 | 0.73 | +0.04 [+0.02, +0.07] (5/0) | 0.81 | +0.13 [+0.07, +0.18] (5/0) |

**Reading (post hoc; no selection).**
1. **Polling-conformance v2 carries most of the refined detectors' false-alarm control.** Without it, refined_all
   changes as follows:
   * F1 −0.20 [−0.28, −0.13], lower on 5/5 seeds;
   * FPR (b) 0.008 → 0.29, Δ +0.28 [+0.11, +0.46], higher on 5/5 seeds (seeds 3 and 7: 0.54 / 0.53);
   * post-R3 FPR +0.37;
   * Tier-2 load +0.11.

   Stage recall rises slightly (C +0.05, D +0.12) because the detector simply alarms more. For refined_t2 the
   effect is the same but smaller: F1 −0.11, FPR (b) +0.16.

   Because the KC-b cascade was not re-tuned, part of this effect may be the cascade re-opening the gate after false
   alarms, as in the earlier abl_cascade_only finding. A single-tier version would separate the two causes; it was
   not run.
2. **Topology and landscapes give a smaller contribution, on the false-alarm side.** Without them (20 instead of 525
   features), refined_all changes as follows:
   * FPR (a) +0.021 [+0.003, +0.055] and FPR (b) +0.021 [+0.002, +0.056], higher on 4/5 seeds;
   * post-R3 FPR +0.028;
   * Tier-2 load +0.04, higher on 5/5 seeds;
   * F1 −0.019 [−0.053, +0.005]: not significant, lower on 3/5 seeds.

   For refined_t2: FPR (b) +0.027 [+0.013, +0.044] on 5/5 seeds; F1 −0.025 (not significant).

   The persistent-homology block therefore lowers false alarms by about 2 percentage points. It does not measurably
   raise F1 on these seeds. A 20-feature detector (rate + CP rank 4 + polling) comes within 0.02 F1 of the full one.
3. **The A2 insertion attack against refined_all was not run.** It would need new attack code. The refined detector
   therefore remains un-attacked; this is a limitation to state in the paper.


### Post hoc single-tier ablation (follow-up to the post hoc ablation; used for NO selection)
Script `experiments/r3_t2_ablation_single_posthoc.py`, sha256 `6360b8656062a4dac1fec19d111e358019cb8191d9f10d9be98b53e3d9d3719d`, logged 2026-12-11 23:34 before it ran.
* **Purpose.** The cascade ablation above cannot separate the effect of the removed features from the KC-b gate
  re-opening after false alarms. The single-tier variants have no gate, so the same ablation on them isolates the
  feature effect.
* **Variants.** refined_all_single and refined_t2_single (frozen single-tier spec of `r3_t2_final.py`:
  family "single", q_hi = 0, i.e. Tier 2 on every window), each full / no_topo / no_poll, on final seeds 3–7.
* **What is retrained.** As in the cascade ablation, only the Tier-2 HGB is refitted on the reduced features; the
  per-seed code is `r3_t2_ablation_posthoc.run_seed`, imported unchanged, with the cascade spec replaced by the
  single-tier spec in memory. No existing file is modified.
* **Checks and outputs.** The full single-tier rows are checked against `refined_all_single` / `refined_t2_single`
  in `r3_t2_s<seed>.json`. Paired Δ = ablation − full with the same bootstrap; secondary, descriptive: per-seed
  (cascade Δ − single-tier Δ). Output `results/r3_t2_ablation_single_posthoc.json`, log
  `results/logs_r3_t2_ablation_single_posthoc.txt`.
* **Amendment, 2026-12-11 23:40, before the re-run.** The first run (started 23:34) stopped at seed 5 inside this script's
  consistency check: a metric stored as JSON null (NaN) in `r3_t2_s5.json` was passed to `float()`. No result file
  was written. Fix: null is read as NaN in the check and in the cascade-vs-single block; nothing else changed. New
  sha256 `b437def007ecb4f1ceb8cd6651ff659291edac85c92c8ea1f018fdf0e88e508c`. Seeds 3–5 are recomputed by the re-run (deterministic HGB).

### Post hoc single-tier ablation results (`results/r3_t2_ablation_single_posthoc.json`)

* The recomputed refined_all_single and refined_t2_single rows equal `r3_t2_s*.json` on all 14 stored metric keys
  (max check 0.0e+00). Tier-2 load is 1.00 in every row (no gate). Feature counts: full 525, no_topo 20, no_poll 519.
* Δ = ablation − full, 95 % CI over seeds (same paired bootstrap as the cascade ablation). "k/5" counts the seeds
  where the ablation is HIGHER / LOWER than the full model.

*refined_all_single* (primary)

| metric | refined_all_single | no_topo | Δ no_topo [CI] (higher/lower k/5) | no_poll | Δ no_poll [CI] (higher/lower k/5) |
|---|---|---|---|---|---|
| F1 | 0.779 | 0.762 | -0.017 [-0.049, +0.006] (1/4) | 0.578 | -0.201 [-0.284, -0.123] (0/5) |
| FPR (a) | 0.0145 | 0.0348 | +0.0203 [+0.0011, +0.0550] (4/1) | 0.2947 | +0.2802 [+0.1068, +0.4573] (5/0) |
| FPR (b) | 0.0078 | 0.0281 | +0.0203 [+0.0014, +0.0554] (5/0) | 0.2877 | +0.2799 [+0.1035, +0.4563] (5/0) |
| clean-support FPR | 0.0136 | 0.0341 | +0.0205 [+0.0013, +0.0553] (4/1) | 0.2941 | +0.2805 [+0.1065, +0.4582] (5/0) |
| recall A | 0.83 | 0.79 | -0.04 [-0.09, -0.00] (1/4) | 0.87 | +0.04 [+0.01, +0.08] (5/0) |
| recall B | 0.56 | 0.58 | +0.02 [+0.00, +0.03] (4/1) | 0.54 | -0.02 [-0.10, +0.08] (2/3) |
| recall C | 0.78 | 0.77 | -0.01 [-0.03, +0.01] (1/4) | 0.84 | +0.06 [+0.03, +0.08] (5/0) |
| recall D | 0.41 | 0.53 | +0.12 [-0.05, +0.35] (3/1) | 0.56 | +0.15 [+0.05, +0.29] (4/0) |

*refined_t2_single* (secondary)

| metric | refined_t2_single | no_topo | Δ no_topo [CI] (higher/lower k/5) | no_poll | Δ no_poll [CI] (higher/lower k/5) |
|---|---|---|---|---|---|
| F1 | 0.720 | 0.700 | -0.019 [-0.046, +0.002] (1/4) | 0.620 | -0.100 [-0.177, -0.041] (0/5) |
| FPR (a) | 0.0303 | 0.0596 | +0.0293 [+0.0109, +0.0565] (5/0) | 0.1689 | +0.1387 [+0.0472, +0.2570] (5/0) |
| FPR (b) | 0.0116 | 0.0360 | +0.0244 [+0.0122, +0.0391] (5/0) | 0.1519 | +0.1403 [+0.0370, +0.2585] (5/0) |
| clean-support FPR | 0.0135 | 0.0388 | +0.0253 [+0.0122, +0.0415] (5/0) | 0.1579 | +0.1445 [+0.0428, +0.2647] (5/0) |
| recall A | 0.80 | 0.73 | -0.07 [-0.17, +0.02] (2/3) | 0.87 | +0.07 [+0.03, +0.11] (4/0) |
| recall B | 0.48 | 0.54 | +0.06 [+0.01, +0.11] (4/1) | 0.46 | -0.03 [-0.06, +0.00] (1/3) |
| recall C | 0.81 | 0.78 | -0.03 [-0.09, +0.03] (2/3) | 0.81 | +0.00 [-0.05, +0.05] (3/2) |
| recall D | 0.22 | 0.42 | +0.21 [+0.07, +0.43] (5/0) | 0.51 | +0.29 [+0.08, +0.63] (5/0) |

*Cascade vs single tier* (cascade Δ from the cascade ablation above; "diff" = per-seed cascade Δ − single-tier Δ,
same bootstrap; descriptive)

| ablation | Δ F1 cascade | Δ F1 single | diff [CI] | Δ FPR (b) cascade | Δ FPR (b) single | diff [CI] |
|---|---|---|---|---|---|---|
| refined_all no_topo | -0.019 | -0.017 | -0.002 [-0.008, +0.007] | +0.0210 | +0.0203 | +0.0007 [-0.0009, +0.0024] |
| refined_all no_poll | -0.202 | -0.201 | -0.001 [-0.009, +0.004] | +0.2839 | +0.2799 | +0.0040 [+0.0002, +0.0093] |
| refined_t2 no_topo | -0.025 | -0.019 | -0.006 [-0.023, +0.008] | +0.0271 | +0.0244 | +0.0027 [-0.0001, +0.0046] |
| refined_t2 no_poll | -0.112 | -0.100 | -0.013 [-0.029, +0.005] | +0.1550 | +0.1403 | +0.0147 [+0.0048, +0.0246] |

**Reading (post hoc; no selection).**
1. **The no_poll effect is a feature effect, not a gate effect.** The single tier has no gate and loses as much as
   the cascade: refined_all_single F1 −0.201 [−0.284, −0.123] (lower on 5/5 seeds) and FPR (b) +0.280
   [+0.104, +0.456] (higher on 5/5). Gate re-opening adds only +0.004 FPR (b) for refined_all (about 1 % of the
   effect) and +0.015 for refined_t2 (about 10 %); its share of the F1 loss is not significant. This answers the
   open point in reading 1 of the cascade ablation.
2. **no_topo looks the same as in the cascade.** FPR (b) rises by +0.020 [+0.001, +0.055] for refined_all_single and
   +0.024 [+0.012, +0.039] for refined_t2_single, higher on 5/5 seeds for both. F1 falls by 0.017 / 0.019, which is
   not significant.
