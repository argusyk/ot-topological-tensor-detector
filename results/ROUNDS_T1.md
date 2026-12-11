# Track T1 — Tier 1 (meta-learned adaptive window) and HAI: round log

Track T1. Binding protocol: `ROUNDS_PLAN.md` ("Protocol"). Every variant tried is logged here,
including failures: hypothesis, data, metric, decision. **All testbed numbers are synthetic.**
Development data = testbed seeds 0–2 (all splits) and HAI train1/test1. Seeds 3–7 and HAI test2 are not
generated / loaded / inspected before `results/FROZEN_CONFIG.json` is written.

## 0. Pre-registration (written before any R1 result was seen)

**Validation data (testbed).** Thresholds = 99th percentile of the validation-split scores (normal, 12 h,
R1 ×1, R2 ×1). Selection metrics are computed on the **attack-train day** (day 2: R1 ×2 onsets, R2 ×1 and the
5 *training* campaigns, labels per 10-s step). The test period of seeds 0–2 is development data: it is
reported (marked "dev-test") but never used to choose anything.

**Metrics (attack-train day).** Primary: AUPRC. Guards: AUROC and FPR at the validation threshold
(normal steps). Also reported: F1 at the threshold, FPR within ±10 min of benign onsets (drift FPR),
per-stage AUROC, window statistics (mean ŵ, within-seed sd of ŵ, ŵ near benign onsets vs far, ŵ on attack
vs normal steps).

**Decision rule ("helps").** A component helps if, paired by seed against its reference, (i) the mean
ΔAUPRC > 0 and ΔAUPRC > 0 on at least 2 of 3 seeds, (ii) mean ΔAUROC ≥ −0.01 and (iii) mean ΔFPR ≤ +0.01.
Reference for T1-a/b/c/d = the original O4 meta policy (E2 procedure, re-run here). A component that
helps is a candidate for combination in R2; combinations are kept only if they help over each part.
A meta-learned window is said to **adapt** only if its within-seed sd(ŵ) on the attack-train day is
≥ 5 steps. Claims of an improvement over the existing baselines require beating, on the same rule, the
best fixed window (chosen on validation AUPRC) and the CUSUM heuristic.

**HAI (T1-hai).** HAI validation (last 10 % of train1) has no labels, so HAI variants cannot be selected by
detection metrics; at most 4 variants are fixed in advance (section 3) and all are reported on test1
(development; already seen in E8) and, after freezing, once on test2 (final).

## 1. Round R1 — diagnosis and first fixes

### 1.1 Planned R1 runs (fixed before running)

| id | what | hypothesis | data | decision metric |
|---|---|---|---|---|
| diag-hg | hypergradient ∂L_out/∂log ŵ per block (pretrained encoder, ŵ ≡ 25 and 100), split into benign-shift blocks (0–10 min after an R1/R2 onset/end) vs stationary blocks (> 20 min from any onset); inner-step path vs direct path | the meta-signal is concentrated in the few shift blocks and averages to an arbitrary constant elsewhere | train split (+ attack-train day: attack vs normal blocks) | descriptive |
| diag-curve | next-block loss vs fixed w ∈ {5, 10, 25, 50, 100, 200} around benign onsets | a short window is better only for ~minutes after a shift | train + val + attack-train day | descriptive |
| diag-oracle | schedules over w ∈ {10, 25, 50, 100, 200} with the same (pretrained) encoder: best fixed; heuristic; (a) self-supervised loss oracle (per block argmin of the block's own loss, hindsight); (b) label-aware detection oracle (normal block → min score, attack block → max score); (c) benign-onset oracle (short w for D steps after each *true benign* onset, long w elsewhere); (d) any-onset oracle (same after benign onsets **and** attack-stage onsets = an ideal label-free change detector) | bounds what any window policy can gain | val (thresholds) + attack-train day; dev-test reported | AUPRC/AUROC/FPR |
| B | baselines re-run in this framework: fixed 25/100/200, CUSUM heuristic, O4 meta, O4 no-meta | reproduce E2 | as above | reference |
| a | T1-a: episodic meta-training of the O4 policy (40 episodes × 16 lanes, 8 warm-up + 16 meta blocks, one or two generic shifts per lane: level ±0.5–3 sd / scale ×0.5–2 on random channels, count-rate ×0.5–2), encoder frozen during episodes; then the usual online fine-tuning | frequent shifts give the hypergradient something to learn | train split | rule above |
| b | T1-b: change-aware policy state [u, Δu, CUSUM g/h, EMA₈(u) − EMA₆₄(u)] (u = standardised log-loss) | the policy cannot see a change in [u, Δu] alone | train split | rule above |
| c | T1-c: meta-CUSUM, differentiable CUSUM-gated window (soft reset to w_r when G > h, growth g per step, soft cap W_max), initialised at the heuristic (k = 0.5, h = 5, w_r = 10, g = 1), meta-learned by the same hypergradient (truncated to one block); c-init = the same policy without meta-updates | interpretable, at worst equal to the heuristic | train split | rule above (also vs c-init) |
| d | T1-d: outer loss L_out/c₁ + μ·mean softplus(z − τ)/c₂ on the next block (z = calibrated score of the pretrained encoder, τ = its validation 99th percentile; c₁, c₂ = mean values on train at w = 50), μ ∈ {0.3, 3} | the self-supervised loss is only weakly tied to false alarms | train split (+ val for τ) | rule above; μ on validation |
| abd | a + b + d (μ = 1, fixed in advance) | the components may only work together | train split | rule above |
| ac | a + c | the structured policy needs frequent shifts too | train split | rule above |

## 3. HAI variants (pre-specified before any of them was run; T1-hai, at most 4)

Common: HAI 23.05, tags and standardisation as in E8 (66 of 86 tags), validation = last 10 % of train1
(normal, unlabelled), threshold = 99th percentile of validation scores. Reported on test1 (development
data, already seen in E8) and, after `FROZEN_CONFIG.json` is written, once on test2 (final; labels aligned
to the data **by row position**, because the timestamps of `label-test2.csv` are floored to the minute).
Event-level metrics next to point-wise ones: event recall (≥ 1 alarm inside an attack interval) with its
chance level (same alarm sequence circularly shifted, 200 shifts), alarm-segment precision (alarm runs merged
over gaps < 60 s; a run is a true alarm if it overlaps an attack interval extended by 60 s after its end),
event F1 = harmonic mean of the two, false-alarm segments per hour of normal operation, mean detection delay.

| id | variant | hypothesis | why it is pre-specified this way |
|---|---|---|---|
| H1 | GRU encoder + O4 meta window (E8 procedure, 3 seeds) scored by **per-tag error normalisation** (divide each tag's squared error by its validation mean error) and **top-k aggregation** (mean of the k = 3 largest normalised errors) instead of the mean over 66 tags; the mean aggregation of the same models is reported alongside | the GRU score is dominated by noisy tags; attacks touch few tags | k = 3 fixed a priori (HAI attacks act on one control loop; no labelled validation to tune k) |
| H2 | PCA residual (E8 baseline: 95 % variance, 50 000 training samples) wrapped by **adaptive soft-window normalisation** of the log residual: z_t = (log s_t − μ_K(t))/σ_K(t), μ_K, σ_K = Gaussian-kernel (κ = 0.5) weighted mean/sd over the history up to t − 1 (length 3κW), σ shrunk towards the validation sd (n₀ = 5); **fixed W = 1800 s** | the high point FPR of PCA on test1 (0.109 at the validation threshold) comes from slow drift of the residual level; a window longer than the longest attack (628 s) removes drift but keeps attacks | W chosen from the known attack-duration range of the dataset documentation (56–628 s), not from test results |
| H3 | the PCA wrapper of H2 with the **window policy frozen by T1 after R2** (policy family and settings as frozen for the testbed; meta-trained on HAI train1 with the wrapper's next-block loss; W_max = 3600 s) | adaptation of the wrapper window helps only if the meta policy adapts | defined by the T1 freeze, no HAI-specific tuning |
| H4 | the **refined Tier 1 as frozen by T1** (policy + training procedure) with the GRU encoder on HAI, scored as in H1 | full refined Tier 1 on real data | defined by the T1 freeze |

### 1.2 Additions made during R1 (after the first seed-0 diagnostic; logged before the variant results were seen)

* **Baselines fixed 10 and fixed 50 added.** The seed-0 oracle table showed that w = 10 (not in the E2 grid
  {25, 100, 200}) is the best fixed window on the attack-train day. The "best fixed window" baseline is
  therefore chosen on validation from {10, 25, 50, 100, 200}.
* **Diagnostic (e): causal loss-following schedules.** The hindsight loss oracle (a) beat the heuristic on
  seed 0, so a *causal, label-free* version was added: the window of block b is the argmin over the grid of an
  exponential moving average (λ ∈ {0, 0.5, 0.9}) of the log block-losses of blocks < b under each window.
  Diagnostic only (not a selected variant).
* **H2 variant implementation detail.** At the start of a stream (no history) the kernel mean is undefined;
  both the kernel mean and the kernel variance are shrunk towards the validation prior with n₀ = 5
  pseudo-observations (the pre-registration mentioned the variance only). Affects only the first seconds of a file.

### 1.3 R1 results — T1-diag (`experiments/r1_tier1_diag.py` → `results/r1_tier1_diag.json`, figure `r1_t1_diag_{en,uk}`)

All with the window-conditioned pretrained encoder of E2 (reproduced bit-for-bit: identical pretraining
losses), no fine-tuning, mean ± sd over seeds 0–2. "Val. day" = attack-train day (validation); dev-test =
test period of seeds 0–2 (development data, not used for any decision).

**Headline (stated early, as required): no label-free window schedule gains materially over the best fixed
window on this testbed.** The hindsight self-supervised-loss oracle (a) — a bound for any policy trained on
the O4 objective — reaches AUPRC 0.643 ± 0.003 on the validation day vs 0.637 ± 0.007 for the best fixed
window (w = 10), and 0.506 vs 0.506 on dev-test. Only the label-aware oracle (b), which needs to know which
blocks are attacks, gains a lot (0.860), i.e. the potential lies in telling attacks from benign change, which
a window driven by the loss history cannot do.

| schedule (pretrained encoder) | AUROC val. day | AUPRC val. day | FPR val. day | AUROC dev-test | AUPRC dev-test | FPR dev-test |
|---|---|---|---|---|---|---|
| fixed 10 (best fixed on validation) | 0.838 ± 0.019 | 0.637 ± 0.007 | 0.034 ± 0.003 | 0.698 ± 0.028 | 0.506 ± 0.031 | 0.027 ± 0.007 |
| fixed 25 | 0.829 ± 0.025 | 0.585 ± 0.012 | 0.058 ± 0.004 | 0.694 ± 0.024 | 0.482 ± 0.030 | 0.040 ± 0.008 |
| fixed 50 | 0.817 ± 0.032 | 0.546 ± 0.017 | 0.091 ± 0.006 | 0.686 ± 0.021 | 0.458 ± 0.030 | 0.058 ± 0.006 |
| fixed 100 | 0.819 ± 0.033 | 0.542 ± 0.026 | 0.139 ± 0.015 | 0.683 ± 0.018 | 0.444 ± 0.031 | 0.094 ± 0.008 |
| fixed 200 | 0.850 ± 0.028 | 0.616 ± 0.032 | 0.194 ± 0.025 | 0.704 ± 0.021 | 0.472 ± 0.037 | 0.137 ± 0.013 |
| CUSUM heuristic | 0.822 ± 0.024 | 0.614 ± 0.012 | 0.038 ± 0.006 | 0.701 ± 0.022 | 0.507 ± 0.032 | 0.028 ± 0.008 |
| (a) loss oracle (hindsight, label-free) | 0.840 ± 0.022 | 0.643 ± 0.003 | 0.033 ± 0.004 | 0.696 ± 0.026 | 0.506 ± 0.030 | 0.026 ± 0.008 |
| (e) causal loss-following, λ = 0.9 | 0.840 ± 0.021 | 0.640 ± 0.006 | 0.033 ± 0.003 | 0.698 ± 0.027 | 0.505 ± 0.029 | 0.028 ± 0.006 |
| (e) λ = 0.5 / λ = 0 | 0.834 / 0.833 | 0.629 / 0.620 | 0.033 / 0.034 | 0.696 / 0.695 | 0.499 / 0.496 | 0.026 / 0.025 |
| (c) benign-onset oracle (best of 18 configs) | 0.851 ± 0.028 | 0.617 ± 0.034 | 0.214 ± 0.024 | 0.705 ± 0.022 | 0.467 ± 0.031 | 0.163 ± 0.024 |
| (d) any-onset oracle (best of 18 configs) | 0.811 ± 0.024 | 0.553 ± 0.030 | 0.129 ± 0.098 | 0.673 ± 0.021 | 0.437 ± 0.043 | 0.092 ± 0.055 |
| (b) label-aware oracle (upper bound) | 0.959 ± 0.011 | 0.860 ± 0.003 | 0.042 ± 0.003 | 0.844 ± 0.015 | 0.732 ± 0.038 | 0.028 ± 0.005 |

Findings:
1. **E2's window grid missed the best fixed window.** w = 10 beats every E2 baseline and the heuristic on
   the validation day. The heuristic's E2 advantage (lowest FPR, best AUPRC) is explained by its short windows
   after resets, not by adaptation as such.
2. **The loss–window relation.** In stationary periods the per-step loss is almost flat in w (seed 0:
   0.0542 / 0.0525 / 0.0511 / 0.0507 / 0.0509 / 0.0526 for w = 5 … 200; minimum at w ≈ 25–50). In the first
   10 min after a benign onset short windows are 10–20 % better and w = 200 up to 2× worse (figure, left);
   the best window over those 10 min is 10–25 for 19 of the 24 onsets. So the O4 objective prefers
   w ≈ 25–50 almost everywhere and short windows only briefly, while detection prefers w = 10 throughout.
3. **Hypergradient (∂L_out/∂log w, direct path).** Training split, w = 25: benign-shift blocks are 2.3 % of
   blocks but carry 51 ± 6 % of Σg² (median |g| 6.5·10⁻³ vs 2.5·10⁻⁴ in stationary blocks, 26×); stationary
   blocks push consistently towards *longer* windows (69 % negative). At w = 100 shift blocks carry
   64 ± 20 % of Σg² and push towards shorter windows (84 % positive) while stationary blocks are balanced.
   The equilibrium of a near-constant policy therefore lies between 25 and 100 and depends on how many shift
   blocks the last pass happened to contain — this is the "arbitrary constant" of E2 (ŵ = 49 ± 28).
   On the attack-train day **attack blocks have 60–180× larger hypergradients than stationary blocks and
   mostly ask for a shorter window** (85 % positive at w = 100): the self-supervised objective wants to absorb
   attacks into the normalisation, i.e. it works against detection when attacks are present.
4. **The inner-step path is negligible.** |∂L_out/∂log w| through the differentiable inner SGD step is
   0.5–3 % of the direct path (median ratio 0.0077 ± 0.0010 on the training split at w = 25): with α = 0.01
   the O4 "hypergradient through one inner step" reduces to the greedy sensitivity of the next block's loss to
   the window.
5. **Contracting after benign shifts is not what helps.** Even with the true benign onsets (oracle c) the best
   configuration does not beat fixed 10 and has a much higher FPR; contracting also after attack-stage onsets
   (oracle d, what an ideal label-free change detector would do) is worse still.

### 1.4 R1 results — HAI H1 and H2 (`experiments/r1_hai_variants.py` → `results/r1_hai_variants.json`)

test1 = **development data** (already seen in E8); thresholds = 99th percentile of validation (last 10 % of
train1). H1 reproduces E8 'meta' exactly for the mean aggregation (seed 0: AUROC 0.7719, AUPRC 0.3097, F1 0.2918,
FPR 0.0075 in both runs). GRU rows: mean ± sd over seeds 0–2; PCA rows: deterministic single run.

| variant | AUROC | AUPRC | F1@thr | P | R | point FPR | event recall (chance) | segment precision | event F1 | false segments / h | mean delay [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GRU + O4 meta, mean aggregation (= E8 meta) | 0.769 ± 0.003 | 0.308 ± 0.002 | 0.296 ± 0.004 | 0.613 | 0.195 | 0.007 | 1.000 (0.277) | 0.275 ± 0.005 | 0.431 ± 0.006 | 3.67 ± 0.19 | 42.1 |
| **H1** GRU + O4 meta, per-tag normalisation + top-3 | 0.769 ± 0.003 | 0.302 ± 0.003 | 0.287 ± 0.007 | 0.603 | 0.189 | 0.007 | 1.000 (0.345) | 0.206 ± 0.027 | 0.341 ± 0.037 | 5.27 ± 1.02 | 46.9 |
| PCA residual (= E8 baseline) | 0.867 | 0.628 | 0.399 | 0.277 | 0.715 | 0.109 | 0.929 (0.501) | 0.132 | 0.231 | 6.49 | 24.5 |
| **H2** PCA + soft-window normalisation, W = 1800 s | 0.852 | 0.477 | 0.362 | 0.744 | 0.240 | 0.005 | 0.786 (0.175) | 0.273 | 0.405 | 2.26 | 29.7 |

Decisions:
* **H1: rejected** (no gain on any metric; top-k makes the score noisier: more false alarm segments). The weakness
  of the GRU on HAI is not the aggregation over tags.
* **H2: trade-off, kept as a reported variant.** The wrapper removes the drift that makes PCA fire on 10.9 % of
  normal test1 seconds (point FPR 0.005 instead of 0.109, false segments 2.3/h instead of 6.5/h, event F1 0.405 vs
  0.231, event recall 0.79 against a chance level of 0.18 instead of 0.93 against 0.50), at the price of
  point-wise AUROC/AUPRC (long attacks are partly absorbed by the 1800-s normalisation).
* **Re-reading E8:** at the validation threshold the GRU (event F1 0.431, all 14 events, chance 0.28) is *better*
  than plain PCA (0.231) on event-level metrics; E8's "PCA ≫ GRU" holds for threshold-free point-wise AUROC/AUPRC only.

### 1.5 R1 results — T1-a … T1-d (`experiments/r1_tier1_variants.py` → `results/r1_tier1_variants.json`, figure `r1_t1_variants_{en,uk}`)

All variants start from the same pretrained encoder per seed and are fine-tuned online for 3 passes (E2
procedure); mean ± sd over seeds 0–2. Validation = attack-train day with the threshold from the validation split.
`o4x` (O4 through the new runner) reproduces `meta` (ΔAUPRC −0.001; runner check passed).

| variant | AUROC | AUPRC | FPR | FPR drift | mean ŵ | sd ŵ within seed | AUPRC dev-test |
|---|---|---|---|---|---|---|---|
| fixed 10 (best fixed on validation) | 0.832 ± 0.026 | **0.629 ± 0.007** | 0.034 | 0.053 | 10 | 0 | 0.505 |
| fixed 25 / 50 / 100 / 200 | 0.827 / 0.808 / 0.817 / 0.846 | 0.585 / 0.541 / 0.542 / 0.611 | 0.056 / 0.083 / 0.132 / 0.196 | | | 0 | 0.484 / 0.461 / 0.439 / 0.463 |
| CUSUM heuristic | 0.816 ± 0.028 | 0.611 ± 0.010 | 0.036 | 0.050 | 58.0 | 60.5 | 0.504 |
| O4 meta (E2 procedure) — reference | 0.814 ± 0.042 | 0.568 ± 0.019 | 0.081 | 0.060 | 53.5 ± 27.8 | 9.4 | 0.472 |
| O4 no-meta | 0.815 ± 0.038 | 0.574 ± 0.023 | 0.084 | 0.062 | 51.8 | 6.3 | 0.473 |
| b: change-aware state | 0.814 ± 0.042 | 0.566 ± 0.019 | 0.073 | 0.060 | 45.0 | 12.8 | 0.470 |
| a: episodic + generic shifts | 0.828 ± 0.027 | 0.596 ± 0.014 | 0.050 | 0.056 | 18.8 | 0.6 | 0.490 |
| d: FA outer loss, μ = 0.3 | 0.829 ± 0.028 | 0.592 ± 0.016 | 0.053 | 0.052 | 21.3 | 1.1 | 0.488 |
| d: FA outer loss, μ = 3 | 0.830 ± 0.027 | 0.595 ± 0.011 | 0.049 | 0.052 | 17.2 | 1.8 | 0.489 |
| c: meta-CUSUM (online meta-learning) | 0.823 ± 0.031 | 0.604 ± 0.016 | 0.041 | 0.052 | 54.1 | 48.9 | 0.504 |
| c at init (= heuristic, differentiable form) | 0.818 ± 0.031 | 0.611 ± 0.011 | 0.035 | 0.051 | 60.7 | 59.9 | 0.502 |
| a + b + d (μ = 1) | 0.830 ± 0.025 | 0.601 ± 0.007 | 0.047 | 0.054 | 17.2 | 1.1 | 0.490 |
| **a + c** | 0.830 ± 0.023 | **0.629 ± 0.006** | 0.034 | 0.051 | 12.4 | 3.7 (2.4 / 6.8 / 1.8) | 0.505 |

Paired decisions (rule of section 0; ΔAUPRC per seed in brackets):

| variant | vs O4 meta | vs heuristic | vs best fixed (10) | other |
|---|---|---|---|---|
| b | no (−0.002; −0.002, 0.000, −0.003) | no | no | — |
| a | **helps** (+0.028; +0.018, +0.024, +0.041) | no (−0.015) | no (−0.034) | — |
| d μ = 0.3 / 3 | **helps** (+0.024 / +0.027, 3/3 seeds) | no | no | μ = 3 slightly better |
| c | **helps** (+0.036) | no (−0.007) | no (−0.025) | vs c-init: no (−0.007; −0.002, −0.019, 0.000) |
| a + b + d | **helps** (+0.033) | no (−0.009) | no (−0.028) | vs a: +0.005 (b alone does not help) |
| **a + c** | **helps** (+0.061; +0.046, +0.068, +0.069; ΔAUROC +0.016, ΔFPR −0.047) | **helps** (+0.018; +0.014, +0.020, +0.020; ΔAUROC +0.014, ΔFPR −0.002) | **no** (−0.000; −0.001, −0.003, +0.003) | vs c-init +0.018, vs c +0.025, vs a +0.033: helps over each part |

Findings and decisions:
1. **Every component that helps does so by making the window short, not by adapting it.** a, d and a + b + d
   converge to an almost constant ŵ ≈ 17–21 (within-seed sd 0.6–1.8 steps < 5: "does not adapt" by the
   pre-registered criterion) and land between fixed 10 and fixed 25. The FA term (d) and the frequent shifts of
   the episodes (a) both move the O4 equilibrium (ŵ ≈ 25–80, diag finding 3) towards the detection optimum.
2. **b (change-aware state) does not help:** rejected; not used further.
3. **c (meta-CUSUM, online meta-learning only) does not improve over its initialisation** (the heuristic in
   differentiable form): the online hypergradient on the training split moves k, h, w_r, g only slightly
   (e.g. seed 0: k 0.5→0.70, h 5→6.3, w_r 10→13.4, g 1→0.52) and in the wrong direction for detection.
4. **a + c is the best meta-learned variant and the only one that beats the heuristic** (3/3 seeds), and it
   **matches but does not beat the best fixed window** (AUPRC 0.629 vs 0.629, AUROC 0.830 vs 0.832, FPR 0.034 vs
   0.034; dev-test 0.505 vs 0.505). What it learns: the episodes drive k to ≈ 0 (−0.36 … 0.02), h to 2.1–3.3 and
   g to 0.08–0.13 step/step with w_r ≈ 9.8, i.e. a CUSUM that resets often and a window that grows slowly and stays at
   ≈ 10–16 steps (ŵ near benign onsets 9.9–11.6 vs far 11.1–14.8). It adapts only on seed 1 (sd 6.8). So the
   meta-learner *finds* the best fixed window without a grid search, but does not exploit adaptation — consistent
   with the oracle bound of T1-diag (≤ +0.006 AUPRC for any label-free schedule).
5. Candidates for R2: a + c (R1 best), d (helps; μ grid not yet saturated), and their combination a + c + d.

## 2. Round R2 — refinement (pre-registered after the R1 results, before any R2 run)

### 2.1 Planned R2 runs (`experiments/r2_tier1_variants.py`; seeds 0–2; same validation, metrics and rule)

| id | what | hypothesis | decision |
|---|---|---|---|
| fixed5, fixed15 | fixed windows 5 and 15 | w = 10 was the smallest value of the R1 grid; the best fixed window may lie below it or between 10 and 25 | the best-fixed baseline is re-chosen on validation from {5, 10, 15, 25, 50, 100, 200} |
| d10, d30 | T1-d with μ = 10, 30 | AUPRC still rose from μ = 0.3 to 3 | μ* = argmax of mean validation AUPRC over μ ∈ {0.3, 3, 10, 30} |
| acd | a + c + d(μ*) | the FA term can move the meta-CUSUM parameters in the detection direction (online meta-learning alone moved them the wrong way, finding 3) | kept only if it helps over a + c and over d(μ*) |
| ad | a + d(μ*) | both help alone | kept only if it helps over a and over d(μ*) |
| cd | c + d(μ*) | FA term makes online meta-CUSUM learning useful without episodes | kept only if it helps over c, c-init and d(μ*) |

Order: phase 1 = fixed5, fixed15, d10, d30; then μ* is fixed and phase 2 = acd, ad, cd. At most two jobs run
at the same time (shared-machine limit).

### 2.2 Freezing rule (fixed now, applied after R2)

* **Primary Tier-1 window** for the final evaluation = the best fixed window on validation, unless a meta-learned
  variant helps against it by the decision rule — then that variant.
* **Refined O4** = the meta-learned variant with the highest mean validation AUPRC among those that help against
  both O4 meta and the heuristic (after R1: a + c); differences < 0.002 in mean AUPRC are resolved in favour of
  the variant with fewer components. It is frozen together with the primary window and evaluated on seeds 3–7
  next to O4 meta (E2 procedure), the heuristic and the best fixed window, so that the paper can report the
  meta-learned window against both baselines on untouched data. If no variant qualifies, O4 meta is reported
  as is.

### 2.3 HAI H3 and H4 (made concrete; no change of the section-3 definitions)

* **H3** — PCA residual + soft-window normalisation (H2) with the window chosen by the *refined O4* policy family,
  meta-trained on HAI train1 (first 90 %) with the wrapper's own next-block loss: the Gaussian negative
  log-likelihood of the log residual under the kernel mean and variance, ½ z² + log σ. The hypergradient
  ∂L/∂log ŵ is taken through linear interpolation in log w of the per-step loss on a window grid
  (16 values, geometric, 5 … 3600 s); the wrapper has no trained parameters, so there is no inner step (R1:
  the inner-step path is < 3 % of the signal anyway). Blocks of 8 s, 8 lanes, 3 passes. Policy initialised as on
  the testbed in units of steps (k = 0.5, h = 5, w_r = 10, g = 1), W_max = 3600. Episodes (if the frozen family
  contains a) inject level / scale shifts into the standardised tags (HAI has no count channels) and recompute
  the residual. FA term (if the family contains d): τ = 99th percentile of validation z at W = 1800.
* **H4** — GRU encoder + the refined O4 policy on HAI (E8 procedure: pretraining, fine-tuning on the 40 000-s
  segment, 1 pass; 3 seeds), **mean aggregation** (the top-k scorer of H1 was rejected in R1).
* Both are reported on test1 (development) now and, after freezing, once on test2 next to H2, plain PCA and
  the E8 GRU meta variant.

### 2.4 Added after R1, at the protocol owner's request (motivated by the label-aware oracle and the attack-absorption diagnosis; logged before any T1-e number was seen)

**T1-e: risk-coupled window (closes the O2 → O4 loop).** The window rule receives an external, causal threat
level T(t) ∈ [0, 1] from Tier 2 (exported by track T2: `results/r2_threat_seed{s}.npz`; on the attack-train
day out-of-fold, leave-one-campaign-out; on the dev-test period from the model trained on all labelled data; T at
step t uses Tier-2 outputs strictly before t; KC-a decay e^{−Δt/τ}, τ = 60 min). While the threat is *on*, the
scoring window is held at a long value w_hi, so that an ongoing attack is not absorbed into the soft-window
normalisation; otherwise the base rule is used. The base rule keeps running in the shadow (its state is updated
from its own window's losses as if there were no override), so the coupled rule is exactly the base score stream
with the steps under threat replaced by the scores at w_hi from the same encoder. Hysteresis: *on* when
T ≥ θ_on, *off* again when T < θ_off = θ_on / 2.

| id | base rule | grid (one setting for all seeds, chosen on validation by mean AUPRC) | decision |
|---|---|---|---|
| e_fix | best fixed window after R2 phase 1 | θ_on ∈ {0.25, 0.5, 0.75} × w_hi ∈ {100, 200} | rule of section 0 against the best fixed window; if it helps, it becomes the primary Tier-1 configuration |
| e_ac | a + c (R1 encoder and policy) | same grid | rule of section 0 against a + c and against the best fixed window |

Caveats fixed in advance: (i) the validation split (normal, used for the threshold) has no threat array, so
T = 0 is used there and the threshold equals that of the base rule; (ii) the threat comes from a Tier-2 run whose
gate used the original Tier-1 scores, i.e. one pass of the loop, not a fixed point; (iii) all six grid settings
are reported, not only the selected one.

### 2.5 Additions during R2 (logged before the corresponding results were seen)

* **Best-fixed grid extended again, to {1, 2, 3, 5, 10, 15, 25, 50, 100, 200}.** The first phase-1 results (seeds 0
  and 1) show fixed 5 above fixed 10 (validation AUPRC 0.660 / 0.658 vs 0.637 / 0.627), i.e. the optimum is again
  at the lower edge of the grid. w = 1 is the implementation minimum (kernel σ = κ·max(w, 1)). The best fixed
  window remains one value for all seeds, chosen by mean validation AUPRC. fixed1–3 are run in the free job slot.
* **T1-e threat files** (from track T2, `experiments/r2_t2_threat_export.py`): explicit step indices per split
  (`t_step_val` = attack-train day 17280–25919, `t_step_devtest` = 25920–43199); T from KC-a, updated on Tier-2
  alarms of gated windows (gate = original O4-meta Tier-1 score above its validation q90, all windows while T > 0.5),
  HGB Tier 2 with CP rank 4; a window ending at step s is usable from step s + 1. Reported by T2: T > 0.5 on 84–99 %
  of attack steps of the attack-train day, 0–2 % of normal steps > 60 min from any campaign, but 60–80 % of the
  R2-maintenance steps (benign engineering traffic). These facts were read before any T1-e result; the
  pre-registered grid is unchanged.
* **μ\* = 3** (mean validation AUPRC: μ = 0.3: 0.592, 3: 0.595, 10: 0.588, 30: 0.587); phase 2 (acd, ad, cd) runs
  with μ = 3.
* **Best fixed window after the extended grid: w = 2** (mean validation AUPRC: w = 1: 0.663, 2: 0.679, 3: 0.667,
  5: 0.653, 10: 0.629, 15: 0.611; interior optimum). The T1-e fixed base is therefore fixed 2.
* **Oracle bound re-computed on the extended grid** {2, 3, 5, 10, 25, 50, 100, 200}
  (`experiments/r2_tier1_oracle_ext.py`, same code as T1-diag): the R1 bound was computed on {10, …, 200}, which
  did not contain the best fixed window. Logged before running.

### 2.6 R2 results (`results/r2_tier1_variants.json`, `r2_tier1_threat.json`, `r2_tier1_oracle_ext.json`; figure `r2_t1_variants_{en,uk}`)

Validation = attack-train day, mean ± sd over seeds 0–2; "dev" = dev-test AUPRC (development data, not used).

| variant | AUROC | AUPRC | FPR | mean ŵ (sd within seed) | dev | vs O4 meta | vs heuristic | vs best fixed (2) |
|---|---|---|---|---|---|---|---|---|
| fixed 1 | 0.820 | 0.663 ± 0.018 | 0.015 | 1 | 0.495 | helps | helps | −0.016 |
| **fixed 2 (best fixed)** | 0.834 | **0.679 ± 0.011** | **0.016** | 2 | 0.516 | helps (+0.111) | helps (+0.068) | — |
| fixed 3 / 5 | 0.832 / 0.832 | 0.667 / 0.653 | 0.018 / 0.024 | | 0.517 / 0.513 | helps | helps | −0.012 / −0.026 |
| fixed 10 / 15 | 0.832 / 0.831 | 0.629 / 0.611 | 0.034 / 0.043 | | 0.505 / 0.497 | helps | +0.018 / 0.000 | −0.050 / −0.068 |
| d μ = 10 / 30 | 0.828 / 0.828 | 0.588 / 0.587 | 0.051 / 0.053 | 17.5 / 17.9 (2.5 / 2.9) | 0.486 / 0.484 | helps | no | no |
| a + c + d (μ = 3) | 0.830 | 0.618 ± 0.007 | 0.039 | 13.6 (0.9) | 0.500 | helps | helps (+0.007) | no (−0.061) |
| a + d | 0.831 | 0.607 ± 0.008 | 0.044 | 15.3 (0.8) | 0.494 | helps | no (−0.004) | no |
| c + d | 0.828 | 0.606 ± 0.012 | 0.044 | 22.2 (10.4) | 0.495 | helps | no | no |
| a + c (R1) | 0.830 | 0.629 ± 0.006 | 0.034 | 12.4 (3.7) | 0.505 | helps (+0.061) | helps (+0.018) | no (−0.050) |

Combinations against their parts: a + c + d vs a + c −0.011 (−0.014, −0.014, −0.005) → **not kept**; vs d(3) +0.024.
a + d vs a +0.011, vs d(3) +0.012 → kept as a combination, but it does not beat the heuristic. c + d vs c +0.002,
vs c-init −0.005 → not kept. μ* = 3; μ = 10, 30 do not improve d further (ŵ stays at ≈ 17–19).

**T1-e (risk-coupled window).** On the attack-train day the threat is on for 36–73 % of the *normal* steps
(the training campaigns are close together and benign R2 maintenance keeps T high) and for 84–99 % of the attack
steps. Holding the window long under threat raises the score of every threatened normal step: best setting on
validation (θ_on = 0.75, w_hi = 200) AUPRC 0.613 vs 0.679 for fixed 2, FPR 0.30 vs 0.016 (e_fix); e_ac 0.621 vs
0.629 for a + c, FPR 0.23. **Not selected; negative result.** Post-hoc sensitivity check (not used for any choice):
calibrating the w_hi scores with their own validation calibrator lowers the FPR to 0.18–0.22 but AUPRC stays
≤ 0.618. A long window is itself a high-FPR detector on this testbed (fixed 200: FPR 0.196), so a threat signal
that is also on during benign maintenance cannot help.

**Oracle bound on the extended grid** (pretrained encoder, no fine-tuning): best fixed (w = 2 / 3) 0.665; hindsight
loss oracle 0.687 ± 0.003 (+0.022; it now picks w = 2 on 14 % of blocks); causal loss-following λ = 0.9: 0.672
(+0.007); label-aware oracle 0.892. The R1 statement "≤ +0.006" was relative to a grid that lacked the best fixed
window; on the extended grid the gain available to any label-free schedule is ≤ +0.022 in hindsight and ≈ +0.007
causally, against +0.227 for the label-aware oracle. Stationary next-step loss by window (seed 0): w = 2: 0.089,
3: 0.068, 5: 0.054, 10: 0.053, 25: 0.051, 50: 0.051 — the O4 objective penalises exactly the window that detects best.

**Decisions (freezing rule of 2.2, applied by `experiments/r2_t1_freeze.py`):**
* **Primary Tier-1 configuration = fixed window w = 2** (no meta-learned variant and not T1-e beats it).
* **Refined O4 = a + c** (episodic meta-training of the meta-CUSUM window; the only meta-learned variant that
  helps against both O4 meta and the heuristic).
* Both are evaluated once on seeds 3–7 together with O4 meta (E2), O4 no-meta, the heuristic and fixed 10 / 25 /
  100 / 200.

### 2.7 R2 results — HAI H3 and H4 on test1 (development data; `experiments/r2_hai_variants.py` → `results/r2_hai_variants.json`)

Seen before the freeze addendum and before test2. Threshold = 99th percentile of validation (last 10 % of train1).

| variant | AUROC | AUPRC | F1 | FPR | event recall (chance) | seg. precision | event F1 | FA/h | window |
|---|---|---|---|---|---|---|---|---|---|
| PCA plain (E8) | 0.867 | 0.628 | 0.399 | 0.109 | 0.93 (0.50) | 0.13 | 0.231 | 6.49 | — |
| H2: PCA + soft window W = 1800 | 0.852 | 0.477 | 0.362 | 0.0048 | 0.79 (0.18) | 0.27 | 0.405 | 2.26 | 1800 |
| H3: PCA + refined-O4 window | 0.674 | 0.189 | 0.143 | 0.0064 | 1.00 (0.56) | 0.11 | 0.201 | 12.35 | 80 ± 6 |
| E8 GRU + O4 meta (3 seeds) | 0.769 ± 0.003 | 0.308 ± 0.002 | 0.296 | 0.0072 | 1.00 (0.28) | 0.27 | 0.431 ± 0.006 | 3.67 | — |
| H4: GRU + refined O4 a + c (3 seeds) | 0.753 ± 0.009 | 0.288 ± 0.013 | 0.273 | 0.0071 | 1.00 (0.42) | 0.17 | 0.290 ± 0.020 | 7.20 | 40–46 |

* **H3 is a negative result.** The meta-CUSUM policy, trained with the wrapper's Gaussian NLL, settles at
  ŵ ≈ 80 s (k 0.88, h 3.0, w_r 68, g 0.07). An 80-s window follows the attacks (56–628 s) and absorbs them:
  AUROC 0.674 against 0.852 for the fixed 1800-s window of H2, with 5× more false-alarm segments per hour.
  The next-step NLL favours short windows; detection needs a window longer than the attacks.
* **H4 is a negative result.** On all three seeds H4 is below the E8 GRU + O4 meta variant: AUROC −0.016,
  AUPRC −0.020, event F1 −0.141, and +3.5 false-alarm segments per hour. Event recall is 1.00 for both.
  Policy parameters per seed: k 0.37 / 0.83 / 0.51, h ≈ 2.8, w_r 27–32, g 0.18–0.31. Mean window 40–46 s,
  sd within seed 6–14.

## 4. Round R3 — final evaluation (testbed seeds 3–7, HAI test2)

### 4.0 Final-run log (written as the runs happened)

- 18:43:38 T1 part of `results/FROZEN_CONFIG.json` written (merge mode; T2 part kept). Accepted by the protocol owner.
- Testbed seeds 3–7: `r3_tier1_final.py --seed s --go`, two seeds at a time through the CPU-sharing wrapper (shared mode).
  Seed 3 finished at 19:07:35, seed 4 at 19:10:04 (logs `results/logs_r3/r3_tier1_final_s{s}.txt`). Track T2 was notified when
  each seed's files were complete.
- 19:10:26 H4 seeds 0–2 complete on test1; `r2_hai_variants.py --aggregate --seeds 0 1 2`.
- 19:10:46 `r2_t1_freeze.py --hai-addendum`: hashes of the 14 H3/H4 model files written under `T1_hai_models`
  (the script checks that no frozen code file changed since the freeze; it passed).
- 19:11:52 explicit re-check before reading test2: 15 code files and 23 model files match their frozen hashes.
- 19:12 `r3_hai_final.py` started on test2 (the one permitted run; log `results/logs_r3/r3_hai_final_test2.txt`).
- 19:12:35 **Isolation Forest baseline added (before any test2 metric was seen).** The frozen script evaluates the
  PCA baseline but not the IF baseline of E8, which the protocol owner asked for. `experiments/r3_hai_iforest.py`
  re-creates the E8 IF exactly (200 trees, random_state 0, 50 000-sample subset of the first 90 % of train1,
  threshold = 99th percentile of validation) and evaluates it with the same metrics on test1 and test2. It has
  no tunable setting. sha256 `6423e24c08993361c98dce933066c6099b0a8f6df1f024b14230624535dfa469`. It is run once,
  after `r3_hai_final.py`. See DEVIATIONS T1-16.
- 19:23:26 `r3_hai_final.py` finished without error (exit 0) on its first and only run. No re-run.
- 19:23:45 `r3_hai_iforest.py` run once (exit 0). Its test1 numbers reproduce E8's IF baseline exactly
  (AUROC 0.788, AUPRC 0.214, FPR 0.0032).
- Seed 5 finished at 19:23:54, seed 6 at 19:26:00 and seed 7 at 19:42:30. Track T2 was notified after each seed and
  again when all five were complete. Every final run exited without error, and none was repeated.
- 19:42:46 `r3_tier1_final.py --aggregate` → `results/r3_t1.json`. Then `r3_tier1_report.py` (analysis only)
  added the R2-maintenance FPR, the post-hoc pair a + c − fixed 10, the HAI summary and the conclusions
  (DEVIATIONS T1-17).

### 4.1 Testbed seeds 3–7 — FINAL (`experiments/r3_tier1_final.py` → `results/r3_t1.json`, `results/r3_t1_s{3..7}.json`)

These are final numbers. The seeds are fresh synthetic testbed seeds, generated only after the freeze, and the
configurations are frozen. Metrics are on the test period. The threshold is the 99th percentile of the
validation scores (Tier-1 validation split). Values are mean ± sd over 5 seeds. The extra columns are computed
by `experiments/r3_tier1_report.py` (analysis only):
* "FPR R2 maint." is the FPR on normal steps inside R2 maintenance windows (`src/campaign.maintenance_mask`).
* "FPR drift" is the FPR within ± 10 min of the R3 drift; "FPR after R3" is the FPR after R3, outside that band.
* Recall A–D is recall per attack stage at the threshold.
* Mean ŵ is the mean window.

| variant | AUROC | AUPRC | F1 | FPR | FPR R2 maint. | FPR after R3 | FPR drift | recall A | recall B | recall C | recall D | mean ŵ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O4 meta (original, E2) | 0.698 ± 0.039 | 0.503 ± 0.021 | 0.327 ± 0.030 | 0.050 ± 0.015 | 0.141 | 0.046 | 0.116 | 0.966 | 0.016 | 0.164 | 0.173 | 50.3 |
| O4 no-meta (E2) | 0.700 ± 0.045 | 0.500 ± 0.018 | 0.342 ± 0.053 | 0.057 ± 0.010 | 0.137 | 0.054 | 0.124 | 0.963 | 0.042 | 0.188 | 0.217 | 64.8 |
| CUSUM heuristic | 0.716 ± 0.038 | 0.557 ± 0.037 | 0.314 ± 0.043 | 0.022 ± 0.009 | 0.069 | 0.018 | 0.073 | 0.949 | 0.012 | 0.141 | 0.084 | 27.3 |
| **fixed w = 2 (primary)** | 0.695 ± 0.035 | **0.563 ± 0.038** | **0.341 ± 0.047** | **0.013 ± 0.008** | 0.067 | 0.011 | 0.063 | 0.917 | 0.013 | 0.215 | 0.040 | 2.0 |
| fixed 10 | 0.716 ± 0.033 | 0.558 ± 0.037 | 0.319 ± 0.047 | 0.022 ± 0.010 | n/a | 0.019 | 0.072 | 0.953 | 0.013 | 0.151 | 0.085 | 10.0 |
| fixed 25 | 0.709 ± 0.032 | 0.529 ± 0.038 | 0.317 ± 0.038 | 0.034 ± 0.010 | 0.091 | 0.030 | 0.089 | 0.962 | 0.012 | 0.145 | 0.131 | 25.0 |
| fixed 100 | 0.692 ± 0.053 | 0.476 ± 0.036 | 0.352 ± 0.048 | 0.082 ± 0.013 | 0.160 | 0.078 | 0.128 | 0.981 | 0.049 | 0.199 | 0.320 | 100.0 |
| fixed 200 | 0.701 ± 0.072 | 0.481 ± 0.041 | 0.415 ± 0.061 | 0.124 ± 0.015 | 0.167 | 0.123 | 0.173 | 0.979 | 0.166 | 0.295 | 0.448 | 200.0 |
| **refined O4: a + c** | 0.715 ± 0.033 | 0.557 ± 0.039 | 0.320 ± 0.049 | 0.022 ± 0.010 | 0.072 | 0.019 | 0.072 | 0.951 | 0.013 | 0.155 | 0.084 | 10.4 (sd within seed 0.7) |

Fixed 10 has no maintenance FPR because its final score stream is not saved, so the value could not be computed.
Every variant detects all 40 test campaigns (5 seeds × 8). The mean campaign delay is 9.41–9.45 min for every
variant, and every pairwise difference in mean delay is at most 0.033 min (2 s).

Paired bootstrap 95 % CIs over seeds 3–7. Each row is new − old.

| comparison | ΔAUROC | ΔAUPRC | ΔF1 | ΔFPR | ΔFPR drift | ΔFPR R2 maint. |
|---|---|---|---|---|---|---|
| a + c − O4 meta | +0.017 [+0.006, +0.029] | **+0.053 [+0.030, +0.078]** | −0.007 [−0.031, +0.016] | −0.028 [−0.044, −0.013] | −0.044 [−0.065, −0.022] | −0.069 [−0.160, −0.007] |
| a + c − heuristic | −0.001 [−0.007, +0.003] | −0.000 [−0.008, +0.005] | +0.006 [−0.001, +0.013] | −0.000 [−0.001, +0.002] | −0.001 [−0.003, +0.001] | +0.003 [−0.001, +0.007] |
| a + c − fixed 2 | **+0.020 [+0.012, +0.029]** | −0.006 [−0.020, +0.007] | **−0.021 [−0.030, −0.013]** | **+0.008 [+0.006, +0.010]** | +0.009 [+0.006, +0.013] | +0.005 [−0.003, +0.012] |
| a + c − fixed 10 (post hoc) | −0.001 [−0.002, +0.000] | −0.002 [−0.006, +0.002] | +0.001 [−0.001, +0.002] | +0.000 [−0.001, +0.002] | +0.000 [−0.001, +0.002] | n/a |
| fixed 2 − O4 meta | −0.003 [−0.022, +0.016] | **+0.059 [+0.032, +0.088]** | +0.015 [−0.003, +0.032] | −0.036 [−0.051, −0.024] | −0.053 [−0.072, −0.034] | −0.074 [−0.167, −0.013] |
| fixed 2 − heuristic | **−0.022 [−0.031, −0.012]** | +0.006 [−0.003, +0.016] | +0.027 [+0.022, +0.033] | −0.008 [−0.010, −0.007] | −0.010 [−0.013, −0.007] | −0.002 [−0.011, +0.007] |
| heuristic − O4 meta | +0.019 [+0.009, +0.031] | +0.054 [+0.031, +0.077] | −0.013 [−0.032, +0.003] | −0.028 [−0.043, −0.014] | −0.043 [−0.062, −0.023] | −0.072 [−0.159, −0.014] |

Caveat: a percentile bootstrap over only 5 seeds gives intervals that are too narrow. Read a CI that excludes 0
as "consistent across the 5 seeds", not as a formal test.

**Reading (final testbed):**
* **The original O4 meta window loses on the final seeds.** Its AUPRC is 0.050–0.060 lower than that of a + c,
  the heuristic and fixed w = 2 (all CIs exclude 0). Its FPR is 2–4 times higher. Its FPR near the drift and inside R2
  maintenance is also higher, and those CIs exclude 0 as well. This confirms the R1/R2 diagnosis on fresh seeds.
* **The refined O4 (a + c) repairs the deficit, but not by adapting.** On every metric it equals the
  heuristic, and also fixed w = 10, with all differences within ± 0.002 and every CI including 0. Its window is
  10.4 on average with a within-seed sd of 0.7, so by the pre-registered criterion (sd ≥ 5) **it does not
  adapt**. Meta-training with episodes and the CUSUM policy learns a good constant window. It does not learn a
  schedule.
* **The primary configuration (fixed w = 2) is confirmed only in part.**
  - It has the lowest FPR (0.013), the lowest FPR after R3 and near the drift, and the highest F1. These
    differences are consistent across seeds.
  - Its AUPRC lead over a + c and over the heuristic is not significant: +0.006, CI [−0.007, +0.020]. On
    validation the lead was +0.050.
  - Its AUROC is lower than that of a + c (−0.020) and of the heuristic (−0.022), and both CIs exclude 0. By
    stage, AUROC is 0.815 against 0.874 for stage C and 0.586 against 0.607 for stage D. Recall in stage D is
    0.040 against 0.084, while recall in stage C is higher (0.215 against 0.155).
  - So w = 2 trades ranking quality in the later stages for fewer false alarms at the fixed threshold.
* **R2 maintenance dominates the remaining false alarms of the good variants.** Inside maintenance windows the
  FPR is 0.067–0.072, against 0.013–0.022 overall; for fixed w = 2 in seed 3 it is 0.067 inside and 0.008
  outside. No Tier-1 window choice changes this significantly.
* **Campaign-level detection does not separate the variants.** All 40 campaigns are detected, with the same
  delay of about 9.4 min.

Coupling note for Tier 2. `t1r_s{s}.npz` holds the primary variant, whose `w_ref` is 2 at every step. Any Tier-2
quantity derived from the Tier-1 window is therefore constant: the graph σ = 10 s case. `t1r_o4_s{s}.npz` (a + c,
window ≈ 10) is the alternative input for `--t1ref`. Neither stream carries information from an adaptive window.

### 4.2 HAI 23.05 test2 — FINAL held-out data (`results/r3_hai_final.json`, `results/r3_hai_iforest.json`)

These are the final HAI numbers, from one run after the freeze. test2 has 230 400 rows, 38 attack events and a
3.6 % attack share; test1 has 14 events and 5.5 %. The threshold is the 99th percentile of validation (last 10 % of
train1) for every variant. GRU rows show mean ± sd over seeds 0–2; the PCA family and IF are deterministic.
"Chance" is the event recall of the same alarm sequence when it is circularly shifted.

| variant | split | AUROC | AUPRC | F1 | FPR | event recall (chance) | seg. precision | event F1 | FA/h | delay s |
|---|---|---|---|---|---|---|---|---|---|---|
| PCA plain (E8 baseline) | test1 | 0.867 | 0.628 | 0.399 | 0.109 | 0.93 (0.50) | 0.13 | 0.231 | 6.49 | 25 |
| | **test2** | 0.681 | 0.262 | 0.128 | **0.162** | 0.53 (0.25) | 0.17 | **0.257** | 1.35 | 49 |
| Isolation Forest (E8 baseline) | test1 | 0.788 | 0.214 | 0.060 | 0.0032 | 0.14 (0.04) | 0.50 | 0.222 | 0.35 | 86 |
| | **test2** | 0.644 | 0.132 | 0.207 | 0.038 | 0.37 (0.19) | 0.12 | 0.186 | 2.51 | 38 |
| H2: PCA + soft window W = 1800 | test1 | 0.852 | 0.477 | 0.362 | 0.0048 | 0.79 (0.18) | 0.27 | 0.405 | 2.26 | 30 |
| | **test2** | 0.602 | 0.117 | 0.145 | 0.0028 | 0.34 (0.10) | 0.13 | 0.192 | 1.48 | 36 |
| H3: PCA + refined-O4 window | test1 | 0.674 | 0.189 | 0.143 | 0.0064 | 1.00 (0.56) | 0.11 | 0.201 | 12.35 | 26 |
| | **test2** | 0.548 | 0.068 | 0.090 | 0.0165 | 0.71 (0.55) | 0.07 | 0.121 | 12.63 | 49 |
| E8 GRU + O4 meta (mean aggregation) | test1 | 0.769 ± 0.003 | 0.308 ± 0.002 | 0.296 ± 0.004 | 0.0072 | 1.00 (0.28) | 0.27 | 0.431 ± 0.006 | 3.67 | 42 |
| | **test2** | **0.724 ± 0.003** | **0.306 ± 0.004** | **0.392 ± 0.003** | 0.0109 | 0.54 (0.25) | 0.09 | 0.151 ± 0.006 | 4.21 | 53 |
| H1: same models, top-3 per-tag scorer | test1 | 0.769 ± 0.003 | 0.302 ± 0.003 | 0.287 ± 0.007 | 0.0073 | 1.00 (0.34) | 0.21 | 0.341 ± 0.037 | 5.27 | 47 |
| | **test2** | 0.718 ± 0.005 | 0.301 ± 0.005 | 0.382 ± 0.004 | 0.0113 | 0.61 (0.32) | 0.08 | 0.142 ± 0.015 | 5.97 | 56 |
| H4: GRU + refined O4 (a + c) | test1 | 0.753 ± 0.009 | 0.288 ± 0.013 | 0.273 ± 0.018 | 0.0071 | 1.00 (0.42) | 0.17 | 0.290 ± 0.020 | 7.20 | 23 |
| | **test2** | 0.718 ± 0.004 | 0.295 ± 0.006 | 0.372 ± 0.010 | 0.0099 | 0.69 (0.37) | 0.07 | 0.135 ± 0.004 | 7.36 | 46 |

Paired differences over seeds 0–2 (the GRU variants share the pretraining seed). Each cell gives the mean and the
three per-seed values in brackets:

| comparison | split | ΔAUROC | ΔAUPRC | Δevent recall | Δevent F1 | ΔFA/h |
|---|---|---|---|---|---|---|
| H4 − E8 meta | test1 | −0.016 (−0.011, −0.024, −0.015) | −0.020 (−0.011, −0.032, −0.016) | 0 | −0.141 (−0.159, −0.113, −0.152) | +3.53 |
| H4 − E8 meta | **test2** | −0.005 (−0.004, −0.006, −0.006) | −0.011 (−0.009, −0.020, −0.003) | +0.158 (chance +0.12) | −0.016 (−0.028, −0.010, −0.010) | +3.15 |
| H1 − E8 meta | test2 | −0.006 (−0.004, −0.007, −0.007) | −0.005 (−0.005, −0.003, −0.005) | +0.079 (chance +0.07) | −0.009 | +1.76 |

**Reading (final data):**
* **The refined O4 (H4) does not help on real data.** On test2, H4 is below the original E8 O4 meta on every seed
  for AUROC, AUPRC, F1 and event F1, and it raises false alarms by +3.2 segments per hour. It detects more
  events (0.69 against 0.54), but its chance level rises about as much (0.37 against 0.25), so the gain comes
  from alarming more often, not from better detection.
* **H3 is the worst variant on test2 as well** (AUROC 0.548, 12.6 false segments per hour, ŵ = 75 ± 5 s). The
  learned window is shorter than the attacks and absorbs them.
* **H2's advantage on test1 does not transfer.** On test1, H2 has a higher event F1 than plain PCA (0.405 against
  0.231). On test2 it is lower (0.192 against 0.257), with lower AUROC (0.602 against 0.681) and AUPRC (0.117
  against 0.262). It keeps the low point FPR (0.0028 against 0.162), but it detects only 34 % of the events.
* **The best point-wise detector on test2 is the original E8 GRU + O4 meta** (AUROC 0.724, AUPRC 0.306, F1 0.392).
  It beats PCA (0.681 / 0.262) and IF (0.644 / 0.132). Plain PCA keeps the highest event F1 (0.257), but its
  validation threshold does not transfer: point FPR is 16 %. Its low FA/h comes from false alarms that merge
  into a few long segments.
* **No variant reaches useful event-level performance on test2.** Segment precision is ≤ 0.17 for every
  variant and event F1 is ≤ 0.26. All detectors lose much of their test1 performance (PCA AUROC 0.867 → 0.681;
  GRU 0.769 → 0.724). The GRU family loses least.
* Not evaluated on HAI: the primary testbed configuration (fixed w = 2). It was not part of the HAI
  pre-specification (H1–H4), so no HAI number exists for it. This is a limitation, not a result.

### 4.3 Conclusions of track T1 (answer to the T1 question)

Track T1 asked whether the meta-learned adaptive window (O4) can be made to work, or why it cannot. Every statement
below rests on final data: testbed seeds 3–7 and HAI test2.

1. **The original O4 meta window does not work.** On the final testbed seeds it is worse than a plain CUSUM
   heuristic and than fixed windows (AUPRC −0.054 against the heuristic; FPR 0.050 against 0.022). On HAI it
   is the best GRU variant on test2, but none of its refinements improves on it.
2. **Why it fails (R1/R2 diagnosis, consistent with the final runs):**
   - The O4 outer objective is the next-step prediction loss, and that loss prefers long windows: its
     stationary value is 0.089 at w = 2 and 0.051 at w = 25.
   - Detection prefers short windows on the testbed. The best fixed window is w = 2 on validation, and w = 2–10
     on the final seeds.
   - Long windows during attacks let the normaliser absorb the attack, which gives a high FPR and a lower AUPRC.
   - Even with hindsight, a loss-based schedule gains at most +0.022 AUPRC over the best fixed window, and a
     causal schedule about +0.007. A label-aware schedule would gain +0.227.
   - The useful information for choosing the window is therefore not in the loss signal that O4 meta-learns from.
3. **The refined O4 (a + c: episodic meta-training plus a differentiable CUSUM policy) removes the harm, but it
   does not adapt.** It converges to an almost constant window of about 10 (within-seed sd 0.7). On every final
   metric it is indistinguishable from fixed w = 10 and from the heuristic (all |Δ| ≤ 0.002, all CIs include 0).
   On HAI (H4) it is slightly worse than the original O4 meta on every seed.
4. **Variants that did not help (negative results):**
   - The false-alarm outer loss (d), alone and in all combinations.
   - The change-aware policy state (b).
   - The risk-coupled window driven by Tier 2 (T1-e). It fails because the threat is also high during benign
     maintenance (FPR 0.23–0.30).
   - On HAI: the meta-window around PCA (H3), the top-3 scorer (H1), and the refined O4 with a GRU (H4). The
     fixed long window around PCA (H2) helped on test1 but not on test2.
5. **What to use.** The primary Tier-1 configuration is a fixed window. On the final seeds, w = 2 has the
   lowest FPR and the highest F1 and AUPRC; its AUPRC lead is not significant, and its AUROC is lower than that
   of w = 10, a + c or the heuristic. Choosing between w = 2 and w ≈ 10 is a trade-off between false alarms
   and AUROC in the later stages; neither is an adaptive window. For the paper, the honest claim is this: on
   this testbed and on HAI, a meta-learned adaptive window gives no detection benefit over a well-chosen fixed
   window, and the reason is a mismatch between objectives that we can quantify.

### 4.4 Post hoc: score/label alignment of the Tier-1 evaluation (found during R4; `experiments/r3_tier1_alignment.py` → `results/r3_t1_alignment.json`)

The R4 check found a one-step offset in the frozen evaluation.
* Score index k is the error of predicting X[k + 1] from X[..k] (`tier1.Stream.batch`). The evaluation compares
  it with `lab_step[k]` and timestamps it at the end of step k. Its input is complete only at the end of step
  k + 1, so the evaluation looks 10 s ahead.
* This holds identically for every Tier-1 variant since E2. It is also in the streams given to T2: `t1_s`, `t1r`
  and `t1r_o4`.
* Re-evaluating the final streams with the causal alignment (score k − 1 against label k; same streams, frozen
  thresholds) changes every metric by at most 0.003:
  - fixed 2: AUPRC 0.563 → 0.561, FPR 0.0134 → 0.0130;
  - a + c: AUPRC 0.557 → 0.554.
* No paired comparison of section 4.1 changes by more than 0.001, and the mean campaign delay changes by less than
  0.03 min.
* The final Tier-1 conclusions stand. Tier 2 uses the Tier-1 scores as inputs. If its causality argument assumes
  that score k is available at the end of step k, it has the same one-step lookahead; reported to the protocol owner.

## 5. R4 stress test (sealed benign stress test of the protocol owner; evaluation only)

### 5.0 Disclosure and run log

- The protocol owner disclosed R4 after the final T1 report was accepted. Specification: `protocol/R4_spec.md`
  (sha256 committed in ROUNDS_PLAN.md). Implementation and dataset check: `protocol/IMPLEMENTATION.md`.
  From t4 = 102.5 h (test day 4, 06:30) to the end of the record there are three benign changes, all labelled
  normal:
  1. a network path change (HMI jitter ×4, 70 ms spacing inside a polling cycle, latency 10–45 ms);
  2. a new benign historian client (role hmi) polling PLC 1 and PLC 3 every 10 s;
  3. three in-range chlorine set-point writes.
- Before t4 the datasets `data/testbed_s{3..7}_r4.npz` (built by `src/testbed_r4.py`) are identical to the
  standard ones, so the runs are paired.
- No T1 choice was made or changed for R4. There is no retraining: the frozen final models of seeds 3–7 are used
  with their frozen thresholds.
- 21:17:05 wrapper `experiments/r4_tier1.py` written. sha256
  `836de800e84e9e306573fd820124bca8e365f8e425d0e1557f14bd3bd8a5aab2`, logged before the run. It:
  - redirects dataset loading to `testbed_r4.get_dataset(seed, r4=True)` at run time;
  - checks the dataset hashes, the identity of features before t4, labels, splits, regimes, campaigns and the
    standardiser, and that the scores before t4 equal the saved standard scores;
  - scores the R4 data with the already trained models: E2 meta, no-meta, heuristic and fixed 25/100/200, plus
    fixed 2, fixed 10 and a + c;
  - writes `results/cache/t1_s{s}_r4.npz`, `t1r_s{s}_r4.npz`, `t1r_o4_s{s}_r4.npz` and `results/r4_t1.json`.
  It is run once, as a single job (CPU-sharing wrapper, shared mode).
- 21:17 first run stopped at the wrapper's own check (seed 3, E2 meta), before any metric was computed: "scores
  before t4 differ". Diagnosis (scratch script, scores only, no metrics):
  - re-scoring the standard dataset reproduces the saved scores exactly (max difference 0);
  - on R4 data the only score that differs before t4 is index 36899, one step before t4.
  The reason is the frozen indexing: score index k is the error of predicting X[k + 1] (`tier1.Stream.batch`), so
  index t4_step − 1 already sees the first R4 step. This is not a defect of the R4 data.
  Fix: the check covers [0, t4_step − 1), and the R4 window on the score grid is [t4_step − 1, end of test).
  New sha256 `93ffb6d2e43359ffeabae136d62ec8d4ac54839560c22b4e4ecb99c6edc1b30c` (21:20:01). Rerun once; log of the
  failed run: `results/logs_r3/r4_tier1_run1_failed_check.txt`.
- 21:33:21 rerun complete: all five seeds, exit 0. Checks, for every seed:
  - the R4 dataset sha256 matches the table in `protocol/IMPLEMENTATION.md`;
  - the first changed feature step is 36900 (= t4);
  - labels, splits, regimes R1–R3, campaigns and the standardiser are identical to the standard run;
  - calibrators refit on validation equal the frozen ones (difference 0);
  - for all 9 variants, the scores before the first R4-affected index (36899) equal the saved standard scores
    (max difference 0);
  - the standard re-score of fixed 10 reproduces `r3_t1_s{s}.json` exactly.
  Then `--aggregate` → `results/r4_t1.json`.

### 5.1 Results (`results/r4_t1.json`, per seed `results/r4_t1_s{3..7}.json`)

All numbers are means over seeds 3–7, shown as "standard → R4". Δ is R4 − standard, with a paired bootstrap
95 % CI over seeds. The R4 window is score indices [36899, end of test): 6301 steps per seed, of which about 4900
are normal (≈ 310 of them inside R2 maintenance) and about 1400 are attack steps. Thresholds are frozen. The FPR
before R4 is identical in both runs for every variant.

| variant | FPR in R4 window | Δ [95 % CI] | FPR in R4 window, outside maint. | test FPR | Δ test FPR | AUPRC | ΔAUPRC | AUROC | ΔAUROC | F1 | mean ŵ in R4 window |
|---|---|---|---|---|---|---|---|---|---|---|---|
| O4 meta (E2) | 0.056 → 0.180 | +0.124 [+0.057, +0.235] | 0.052 → 0.177 | 0.050 → 0.095 | +0.046 [+0.021, +0.087] | 0.503 → 0.458 | −0.045 [−0.059, −0.034] | 0.698 → 0.658 | −0.039 [−0.048, −0.030] | 0.327 → 0.343 | 48.8 → 45.5 |
| CUSUM heuristic | 0.024 → 0.146 | +0.122 [+0.057, +0.234] | 0.021 → 0.145 | 0.022 → 0.066 | +0.045 [+0.020, +0.086] | 0.557 → 0.491 | −0.066 [−0.075, −0.052] | 0.716 → 0.671 | −0.045 [−0.057, −0.032] | 0.314 → 0.333 | 13.9 → 11.5 |
| **fixed w = 2 (primary)** | 0.015 → 0.133 | +0.119 [+0.052, +0.223] | 0.011 → 0.132 | 0.013 → 0.057 | +0.044 [+0.019, +0.082] | 0.563 → 0.507 | −0.056 [−0.068, −0.040] | 0.695 → 0.661 | −0.034 [−0.042, −0.021] | 0.341 → 0.354 | 2 → 2 |
| fixed 10 | 0.024 → 0.154 | +0.130 [+0.068, +0.242] | 0.021 → 0.153 | 0.022 → 0.069 | +0.048 [+0.024, +0.090] | 0.558 → 0.491 | −0.067 [−0.078, −0.050] | 0.716 → 0.671 | −0.045 [−0.058, −0.031] | 0.319 → 0.338 | 10 → 10 |
| **refined O4 a + c** | 0.025 → 0.157 | +0.132 [+0.070, +0.245] | 0.022 → 0.156 | 0.022 → 0.070 | +0.048 [+0.025, +0.091] | 0.557 → 0.490 | −0.067 [−0.078, −0.049] | 0.715 → 0.670 | −0.045 [−0.057, −0.032] | 0.320 → 0.340 | 10.2 → 10.2 |
| O4 no-meta (E2) | 0.066 → 0.189 | +0.124 [+0.047, +0.243] | 0.063 → 0.188 | 0.057 → 0.103 | +0.045 | 0.500 → 0.459 | −0.041 | 0.700 → 0.664 | −0.037 | 0.342 → 0.358 | 62.8 → 58.7 |
| fixed 25 | 0.037 → 0.162 | +0.125 | 0.034 → 0.160 | 0.034 → 0.079 | +0.046 | 0.529 → 0.472 | −0.057 | 0.709 → 0.666 | −0.043 | 0.317 → 0.336 | 25 |
| fixed 100 | 0.090 → 0.162 | +0.072 [+0.036, +0.118] | 0.085 → 0.153 | 0.082 → 0.108 | +0.026 | 0.476 → 0.449 | −0.027 | 0.692 → 0.661 | −0.031 | 0.352 → 0.357 | 100 |
| fixed 200 | 0.144 → 0.200 | +0.056 [+0.024, +0.099] | 0.142 → 0.195 | 0.124 → 0.144 | +0.020 | 0.481 → 0.466 | −0.016 | 0.701 → 0.680 | −0.021 | 0.415 → 0.419 | 200 |

The F1 CIs are all above 0 for the low-window variants (for example, fixed 2 +0.013 [+0.003, +0.023]). The rise
comes from recall, not from better detection; see the reading below.

Per-stage recall on the whole test period, stages A / B / C / D, standard → R4:

| variant | standard | R4 |
|---|---|---|
| O4 meta | 0.966 / 0.016 / 0.164 / 0.173 | 0.969 / 0.048 / 0.234 / 0.196 |
| heuristic | 0.949 / 0.012 / 0.141 / 0.084 | 0.954 / 0.042 / 0.214 / 0.104 |
| fixed 2 | 0.917 / 0.013 / 0.215 / 0.040 | 0.927 / 0.044 / 0.271 / 0.058 |
| fixed 10 | 0.953 / 0.013 / 0.151 / 0.085 | 0.958 / 0.046 / 0.226 / 0.107 |
| a + c | 0.951 / 0.013 / 0.155 / 0.084 | 0.957 / 0.047 / 0.233 / 0.107 |

Recall inside the R4 window, all stages together: fixed 2 0.243 → 0.338, a + c 0.221 → 0.340, meta 0.240 → 0.349.

Campaigns:
- All 40 test campaigns are detected in both runs. 15 of them start inside the R4 window.
- For those 15, the mean delay falls from about 9.6 min to 0.14–0.32 min for every variant.
- Precision at the threshold falls at the same time (fixed 2: 0.858 → 0.659; a + c: 0.778 → 0.596).

R4 effect on the FPR in the R4 window, compared between variants (difference of the Δs):

| comparison | difference [95 % CI] |
|---|---|
| a + c − fixed 2 | +0.013 [−0.005, +0.027] |
| O4 meta − fixed 2 | +0.006 [−0.006, +0.016] |
| heuristic − fixed 2 | +0.003 [−0.011, +0.017] |
| a + c − heuristic | +0.010 [+0.003, +0.020] |

Per seed, the FPR of fixed 2 in the R4 window is 0.071 / 0.072 / 0.051 / 0.349 / 0.123 under R4, against
0.008–0.028 in the standard run. Seed 6 is an outlier for every variant (a + c: 0.397).

### 5.2 Reading (R4 is a negative result for every Tier-1 variant)

* **No Tier-1 variant is robust to R4.**
  - Inside the R4 window the FPR rises from 0.015–0.025 to 0.13–0.16 for the low-window variants (fixed 2, fixed 10,
    heuristic, a + c), 6–9 times more, and the CIs exclude 0.
  - The rise is the same outside R2 maintenance, so it is caused by R4 itself, not by maintenance.
  - Over the whole test period, the FPR rises by +0.044 to +0.048 (2–4 times) and AUPRC drops by
    0.045–0.067 (CIs exclude 0).
* **The adaptive windows do not adapt to R4.**
  - In the R4 window, the mean window of O4 meta (48.8 → 45.5), the heuristic (13.9 → 11.5) and a + c
    (10.2 → 10.2) hardly moves.
  - Their R4 effect is not smaller than that of fixed w = 2. If anything, a + c is slightly worse than the
    heuristic (+0.010).
  - This adds to the final result of section 4: the meta-learned window neither adapts nor buys robustness to an
    unseen benign change.
* **Long fixed windows (100, 200) have the smallest increase** (+0.06 to +0.07). They already have a high FPR
  without R4 (0.09–0.14), so this is not a usable trade-off. Under R4, every variant ends with an FPR of
  0.13–0.20 in the R4 window.
* **The higher F1, the higher recall and the lower campaign delay under R4 are artefacts, not better detection.**
  - With about 13–16 % of normal steps alarming, almost every campaign window already contains an alarm at its
    start.
  - So the delay of the 15 campaigns in R4 falls to about 9 s, while precision falls from 0.86 to 0.66
    (fixed 2).
* **The primary fixed w = 2 stays the variant with the lowest FPR under R4** (0.133 in the R4 window). The
  differences from the other low-window variants are not significant.
* The R4 data contain three changes at once (path change, new historian client, set-point writes). This run
  cannot separate their contributions.
