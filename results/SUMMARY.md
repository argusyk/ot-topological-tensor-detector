# D2 — results summary (single source of truth for the paper)

Generated on 2026-12-11 by `python experiments/make_summary.py` from the JSON files in `results/`. All testbed results are on **synthetic** data (see `docs/testbed.md`); E8 uses real HAI 23.05 telemetry (Tier 1 only). Values: mean ± sd over 3 seeds unless stated. Deviations from the original specification: `results/DEVIATIONS.md`.

## E2

| variant | AUROC | AUPRC | F1@thr99 | best-F1 (oracle) | FPR | FPR drift ±10 min | FPR stationary | FPR after R3 | mean ŵ [steps] | within-seed sd ŵ |
|---|---|---|---|---|---|---|---|---|---|---|
| meta | 0.690 ± 0.024 | 0.472 ± 0.054 | 0.319 ± 0.020 | 0.476 ± 0.035 | 0.050 ± 0.019 | 0.130 ± 0.088 | 0.034 ± 0.001 | 0.047 ± 0.018 | 49.0 ± 28.0 | 6.9 ± 7.4 |
| nometa | 0.688 ± 0.024 | 0.473 ± 0.059 | 0.339 ± 0.001 | 0.473 ± 0.039 | 0.054 ± 0.021 | 0.142 ± 0.089 | 0.033 ± 0.006 | 0.051 ± 0.019 | 48.9 ± 36.9 | 4.5 ± 4.4 |
| heuristic | 0.696 ± 0.021 | 0.504 ± 0.034 | 0.316 ± 0.034 | 0.478 ± 0.019 | 0.027 ± 0.008 | 0.083 ± 0.028 | 0.019 ± 0.007 | 0.024 ± 0.009 | 29.0 ± 1.8 | 43.7 ± 2.5 |
| fixed25 | 0.693 ± 0.022 | 0.484 ± 0.035 | 0.312 ± 0.018 | 0.479 ± 0.028 | 0.037 ± 0.007 | 0.097 ± 0.047 | 0.026 ± 0.008 | 0.034 ± 0.010 | 25.0 ± 0.0 | 0.0 ± 0.0 |
| fixed100 | 0.677 ± 0.016 | 0.439 ± 0.028 | 0.364 ± 0.013 | 0.469 ± 0.031 | 0.087 ± 0.007 | 0.162 ± 0.093 | 0.070 ± 0.024 | 0.084 ± 0.017 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| fixed200 | 0.692 ± 0.018 | 0.463 ± 0.036 | 0.428 ± 0.045 | 0.479 ± 0.038 | 0.139 ± 0.015 | 0.224 ± 0.129 | 0.112 ± 0.033 | 0.139 ± 0.029 | 200.0 ± 0.0 | 0.0 ± 0.0 |

| variant | AUROC A | AUROC B | AUROC C | AUROC D | recall A | recall B | recall C | recall D |
|---|---|---|---|---|---|---|---|---|
| meta | 0.975 ± 0.011 | 0.478 ± 0.053 | 0.821 ± 0.024 | 0.671 ± 0.158 | 0.844 ± 0.134 | 0.003 ± 0.002 | 0.129 ± 0.026 | 0.209 ± 0.147 |
| nometa | 0.976 ± 0.010 | 0.477 ± 0.052 | 0.816 ± 0.029 | 0.676 ± 0.164 | 0.866 ± 0.131 | 0.006 ± 0.002 | 0.165 ± 0.038 | 0.236 ± 0.160 |
| heuristic | 0.979 ± 0.012 | 0.506 ± 0.048 | 0.829 ± 0.015 | 0.615 ± 0.108 | 0.782 ± 0.161 | 0.004 ± 0.003 | 0.154 ± 0.041 | 0.110 ± 0.033 |
| fixed25 | 0.975 ± 0.011 | 0.492 ± 0.056 | 0.826 ± 0.012 | 0.639 ± 0.117 | 0.802 ± 0.142 | 0.003 ± 0.002 | 0.121 ± 0.014 | 0.166 ± 0.066 |
| fixed100 | 0.972 ± 0.006 | 0.452 ± 0.059 | 0.779 ± 0.017 | 0.739 ± 0.111 | 0.948 ± 0.039 | 0.025 ± 0.024 | 0.169 ± 0.039 | 0.344 ± 0.121 |
| fixed200 | 0.977 ± 0.002 | 0.489 ± 0.064 | 0.738 ± 0.036 | 0.802 ± 0.066 | 0.998 ± 0.001 | 0.139 ± 0.079 | 0.259 ± 0.105 | 0.518 ± 0.085 |

| variant | ŵ near shifts | ŵ far from shifts | ŵ attack steps | ŵ normal steps | train time [s] | scoring time [s] |
|---|---|---|---|---|---|---|
| meta | 48.1 ± 27.5 | 49.0 ± 28.1 | 46.9 ± 27.4 | 49.7 ± 28.2 | 99.5 ± 3.5 | 8.5 ± 0.3 |
| nometa | 48.5 ± 36.4 | 48.9 ± 36.9 | 47.6 ± 36.7 | 49.3 ± 36.9 | 31.5 ± 0.8 | 8.8 ± 0.7 |
| heuristic | 32.4 ± 1.5 | 28.8 ± 1.9 | 23.2 ± 8.2 | 30.7 ± 2.5 | 25.4 ± 0.8 | 7.8 ± 0.5 |

## E3

| method | P | R | F1 | FPR | FPR drift | FPR after R3 | stage macro-F1 | campaign det. | early (before C) | delay [min] | frac. to Tier 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two_tier_meta | 0.915 ± 0.098 | 0.435 ± 0.066 | 0.589 ± 0.077 | 0.0121 ± 0.0128 | 0.0042 ± 0.0037 | 0.0148 ± 0.0152 | 0.605 ± 0.066 | 0.958 ± 0.072 | 1.000 ± 0.000 | 1.5 ± 1.0 | 0.343 ± 0.065 |
| two_tier_meta_unsup | 0.601 ± 0.168 | 0.143 ± 0.041 | 0.230 ± 0.063 | 0.0318 ± 0.0153 | 0.0611 ± 0.0947 | 0.0324 ± 0.0156 | – | 0.833 ± 0.191 | 0.783 ± 0.029 | 28.0 ± 20.7 | 0.343 ± 0.065 |
| single_tier_meta | 0.883 ± 0.135 | 0.537 ± 0.073 | 0.665 ± 0.081 | 0.0237 ± 0.0271 | 0.0081 ± 0.0029 | 0.0295 ± 0.0374 | 0.676 ± 0.072 | 0.958 ± 0.072 | 1.000 ± 0.000 | 1.1 ± 0.2 | – |
| o5_fixed_single | 0.669 ± 0.269 | 0.471 ± 0.176 | 0.498 ± 0.057 | 0.1316 ± 0.1794 | 0.0501 ± 0.0699 | 0.1804 ± 0.2584 | 0.531 ± 0.024 | 0.958 ± 0.072 | 0.958 ± 0.072 | 7.9 ± 11.0 | – |
| tier1_only_meta | 0.652 ± 0.129 | 0.214 ± 0.017 | 0.322 ± 0.034 | 0.0388 ± 0.0151 | 0.0916 ± 0.0586 | 0.0364 ± 0.0169 | – | 0.917 ± 0.144 | 1.000 ± 0.000 | 0.6 ± 0.1 | – |
| lstm_ae | 0.786 ± 0.067 | 0.535 ± 0.100 | 0.635 ± 0.093 | 0.0467 ± 0.0029 | 0.0874 ± 0.0268 | 0.0448 ± 0.0172 | – | 1.000 ± 0.000 | 1.000 ± 0.000 | 4.7 ± 7.1 | – |
| iforest | 0.199 ± 0.344 | 0.014 ± 0.024 | 0.026 ± 0.044 | 0.0068 ± 0.0033 | 0.0718 ± 0.0264 | 0.0021 ± 0.0036 | – | 0.125 ± 0.125 | 0.067 ± 0.115 | 85.3 ± 119.3 | – |

| method | recall A | recall B | recall C | recall D | macro-F1 (attack stages) |
|---|---|---|---|---|---|
| two_tier_meta | 0.929 ± 0.037 | 0.062 ± 0.058 | 0.705 ± 0.153 | 0.344 ± 0.124 | 0.529 ± 0.081 |
| two_tier_meta_unsup | 0.482 ± 0.192 | 0.003 ± 0.006 | 0.008 ± 0.011 | 0.345 ± 0.077 | – |
| single_tier_meta | 0.932 ± 0.037 | 0.230 ± 0.151 | 0.731 ± 0.162 | 0.515 ± 0.185 | 0.616 ± 0.087 |
| o5_fixed_single | 0.888 ± 0.091 | 0.221 ± 0.252 | 0.645 ± 0.345 | 0.247 ± 0.130 | 0.453 ± 0.040 |
| tier1_only_meta | 0.811 ± 0.119 | 0.003 ± 0.003 | 0.151 ± 0.116 | 0.150 ± 0.130 | – |
| lstm_ae | 1.000 ± 0.000 | 0.016 ± 0.022 | 0.768 ± 0.219 | 0.963 ± 0.018 | – |
| iforest | 0.067 ± 0.116 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – |

- seed 0: R* = 12, R_CORCONDIA = 2, fraction of test windows to Tier 2 = 0.392
- seed 1: R* = 12, R_CORCONDIA = 1, fraction of test windows to Tier 2 = 0.369
- seed 2: R* = 12, R_CORCONDIA = 1, fraction of test windows to Tier 2 = 0.269

| period, 6-h chunk (start [h]) | R* (λ=0.1) | R* (λ=1) | R* (λ=10) | R_CORCONDIA |
|---|---|---|---|---|
| train 0 (1) | 12 | 1 | 1 | 1 |
| train 1 (7) | 11 | 11 | 1 | 1 |
| train 2 (13) | 12 | 12 | 1 | 1 |
| train 3 (19) | 3 | 1 | 1 | 1 |
| train 4 (25) | 11 | 1 | 1 | 1 |
| test 0 (72) | 3 | 1 | 1 | 3 |
| test 1 (78) | 12 | 12 | 1 | 3 |
| test 2 (84) | 11 | 11 | 1 | 2 |
| test 3 (90) | 12 | 1 | 1 | 2 |
| test 4 (96) | 1 | 1 | 1 | 2 |
| test 5 (102) | 12 | 12 | 1 | 1 |
| test 6 (108) | 12 | 12 | 1 | 1 |
| test 7 (114) | 12 | 1 | 1 | 2 |

## E3 latency (exclusive)

| quantity | value |
|---|---|
| t1_encoder_ms_per_step | 4.797 |
| t1_policy_ms_per_call | 0.326 |
| t1_ms_per_step | 4.838 |
| t1_ms_per_window | 29.029 |
| t2_ms_per_window_meta | 40.268 |
| t2_ms_per_window_fixed100 | 46.684 |
| t2_ms_per_window_fixed200 | 54.108 |
| frac_windows_tier2 | 0.392 |
| e2e_ms_per_window_two_tier | 44.829 |
| e2e_ms_per_window_single_tier_meta | 69.297 |
| e2e_ms_per_window_o5_fixed100_single | 46.684 |
| mean_w_meta_test | 24.998 |
| cpu_percent_before | 1.300 |
| cpu_percent_after | 1.500 |

## E4

| variant | F1 | P | R | FPR | stage macro-F1 | campaign det. | early | frac. to Tier 2 |
|---|---|---|---|---|---|---|---|---|
| coupling_meta_two_tier | 0.589 ± 0.077 | 0.915 ± 0.098 | 0.435 ± 0.066 | 0.0121 ± 0.0128 | 0.605 ± 0.066 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| coupling_meta_single | 0.665 ± 0.081 | 0.883 ± 0.135 | 0.537 ± 0.073 | 0.0237 ± 0.0271 | 0.676 ± 0.072 | 0.958 ± 0.072 | 1.000 ± 0.000 | – |
| coupling_fixed100_two_tier | 0.514 ± 0.061 | 0.802 ± 0.135 | 0.389 ± 0.084 | 0.0356 ± 0.0320 | 0.522 ± 0.034 | 0.958 ± 0.072 | 0.958 ± 0.072 | 0.348 ± 0.054 |
| coupling_fixed100_single | 0.498 ± 0.057 | 0.669 ± 0.269 | 0.471 ± 0.176 | 0.1316 ± 0.1794 | 0.531 ± 0.024 | 0.958 ± 0.072 | 0.958 ± 0.072 | – |
| coupling_heuristic_two_tier | 0.609 ± 0.025 | 0.780 ± 0.098 | 0.504 ± 0.032 | 0.0481 ± 0.0238 | 0.617 ± 0.026 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.403 ± 0.116 |
| coupling_heuristic_single | 0.623 ± 0.079 | 0.632 ± 0.217 | 0.678 ± 0.128 | 0.1702 ± 0.1665 | 0.676 ± 0.052 | 1.000 ± 0.000 | 1.000 ± 0.000 | – |
| feat_no_topo_two_tier | 0.563 ± 0.096 | 0.905 ± 0.097 | 0.413 ± 0.094 | 0.0138 ± 0.0133 | 0.548 ± 0.077 | 1.000 ± 0.000 | 0.958 ± 0.072 | 0.343 ± 0.065 |
| feat_no_topo_single | 0.663 ± 0.105 | 0.869 ± 0.137 | 0.548 ± 0.126 | 0.0290 ± 0.0311 | 0.634 ± 0.102 | 1.000 ± 0.000 | 0.958 ± 0.072 | – |
| feat_no_cp_two_tier | 0.466 ± 0.126 | 0.679 ± 0.059 | 0.361 ± 0.133 | 0.0547 ± 0.0110 | 0.472 ± 0.071 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| feat_no_cp_single | 0.502 ± 0.108 | 0.504 ± 0.062 | 0.506 ± 0.157 | 0.1627 ± 0.0272 | 0.512 ± 0.069 | 1.000 ± 0.000 | 1.000 ± 0.000 | – |
| rank_2_two_tier | 0.622 ± 0.065 | 0.845 ± 0.122 | 0.496 ± 0.062 | 0.0305 ± 0.0238 | 0.584 ± 0.065 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| rank_2_single | 0.695 ± 0.089 | 0.756 ± 0.214 | 0.695 ± 0.155 | 0.0969 ± 0.1106 | 0.652 ± 0.080 | 1.000 ± 0.000 | 1.000 ± 0.000 | – |
| rank_4_two_tier | 0.635 ± 0.059 | 0.856 ± 0.083 | 0.505 ± 0.047 | 0.0275 ± 0.0143 | 0.595 ± 0.085 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| rank_4_single | 0.754 ± 0.063 | 0.819 ± 0.116 | 0.714 ± 0.118 | 0.0553 ± 0.0432 | 0.688 ± 0.095 | 1.000 ± 0.000 | 1.000 ± 0.000 | – |
| rank_8_two_tier | 0.573 ± 0.037 | 0.863 ± 0.157 | 0.434 ± 0.034 | 0.0251 ± 0.0303 | 0.565 ± 0.053 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| rank_8_single | 0.614 ± 0.109 | 0.737 ± 0.323 | 0.602 ± 0.121 | 0.1326 ± 0.1997 | 0.613 ± 0.083 | 0.958 ± 0.072 | 1.000 ± 0.000 | – |
| meta_notemp_two_tier | 0.581 ± 0.086 | 0.909 ± 0.098 | 0.428 ± 0.078 | 0.0129 ± 0.0125 | 0.603 ± 0.068 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| meta_notemp_single | 0.661 ± 0.093 | 0.888 ± 0.114 | 0.531 ± 0.098 | 0.0215 ± 0.0209 | 0.674 ± 0.080 | 0.958 ± 0.072 | 1.000 ± 0.000 | – |
| meta_nosrc_two_tier | 0.577 ± 0.018 | 0.907 ± 0.124 | 0.427 ± 0.027 | 0.0156 ± 0.0210 | 0.591 ± 0.032 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| meta_nosrc_single | 0.657 ± 0.015 | 0.860 ± 0.203 | 0.555 ± 0.087 | 0.0404 ± 0.0626 | 0.665 ± 0.044 | 0.958 ± 0.072 | 1.000 ± 0.000 | – |
| gate_q0 | 0.665 ± 0.081 | 0.883 ± 0.135 | 0.537 ± 0.073 | 0.0237 ± 0.0271 | 0.676 ± 0.072 | 0.958 ± 0.072 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| gate_q50 | 0.662 ± 0.077 | 0.885 ± 0.136 | 0.533 ± 0.067 | 0.0232 ± 0.0275 | 0.674 ± 0.070 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.877 ± 0.013 |
| gate_q70 | 0.645 ± 0.065 | 0.889 ± 0.130 | 0.509 ± 0.055 | 0.0212 ± 0.0249 | 0.657 ± 0.058 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.742 ± 0.024 |
| gate_q80 | 0.626 ± 0.070 | 0.900 ± 0.120 | 0.482 ± 0.058 | 0.0172 ± 0.0200 | 0.643 ± 0.063 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.596 ± 0.067 |
| gate_q90 | 0.589 ± 0.077 | 0.915 ± 0.098 | 0.435 ± 0.066 | 0.0121 ± 0.0128 | 0.605 ± 0.066 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.343 ± 0.065 |
| gate_q95 | 0.551 ± 0.062 | 0.923 ± 0.087 | 0.393 ± 0.049 | 0.0098 ± 0.0101 | 0.568 ± 0.058 | 0.958 ± 0.072 | 1.000 ± 0.000 | 0.218 ± 0.020 |
| gate_q99 | 0.320 ± 0.013 | 0.912 ± 0.086 | 0.194 ± 0.007 | 0.0061 ± 0.0057 | 0.421 ± 0.016 | 0.917 ± 0.144 | 1.000 ± 0.000 | 0.083 ± 0.006 |

## E5

| quantity (test stages D, all seeds) | value |
|---|---|
| n_D_stages | 16 |
| frac_corr_increases | 1.0000 |
| frac_orig_increases | 0.1250 |
| frac_orig_decreases | 0.8750 |
| mean_d_rs_corr | 0.1706 |
| mean_d_rs_orig | -0.0393 |
| mean_corr_protection_part_D | 0.1464 |
| mean_orig_protection_part_D | -0.1464 |
| frac_orig_protection_part_negative | 1.0000 |

| seed | campaign | D kind | RS_corr before D | RS_corr during D | RS_orig before D | RS_orig during D | P_DoS before | P_DoS during |
|---|---|---|---|---|---|---|---|---|
| 0 | 100 | listen_only | 0.182 | 0.227 | 0.254 | 0.217 | 0.472 | 0.409 |
| 0 | 103 | flood | 0.175 | 0.504 | 0.267 | 0.205 | 0.470 | 0.252 |
| 0 | 104 | listen_only | 0.209 | 0.308 | 0.299 | 0.265 | 0.469 | 0.385 |
| 0 | 106 | listen_only | 0.235 | 0.284 | 0.314 | 0.305 | 0.452 | 0.415 |
| 0 | 107 | listen_only | 0.194 | 0.205 | 0.279 | 0.267 | 0.462 | 0.445 |
| 1 | 100 | listen_only | 0.336 | 0.416 | 0.276 | 0.219 | 0.371 | 0.292 |
| 1 | 101 | listen_only | 0.225 | 0.327 | 0.317 | 0.235 | 0.461 | 0.345 |
| 1 | 103 | flood | 0.205 | 0.597 | 0.328 | 0.206 | 0.483 | 0.218 |
| 1 | 104 | flood | 0.207 | 0.532 | 0.295 | 0.263 | 0.472 | 0.283 |
| 1 | 106 | flood | 0.212 | 0.460 | 0.288 | 0.215 | 0.456 | 0.271 |
| 2 | 100 | listen_only | 0.017 | 0.144 | 0.027 | 0.093 | 0.492 | 0.355 |
| 2 | 101 | listen_only | 0.554 | 0.555 | 0.183 | 0.178 | 0.208 | 0.205 |
| 2 | 103 | flood | 0.212 | 0.421 | 0.289 | 0.214 | 0.455 | 0.284 |
| 2 | 104 | flood | 0.229 | 0.487 | 0.323 | 0.274 | 0.463 | 0.301 |
| 2 | 105 | flood | 0.209 | 0.388 | 0.285 | 0.230 | 0.457 | 0.315 |
| 2 | 106 | listen_only | 0.079 | 0.356 | 0.137 | 0.148 | 0.480 | 0.251 |

## E6

| data / defence | recall C (steps) | recall C first 10 min | recall all attack steps | FPR | AUROC C vs normal | mean ŵ in C | mean ŵ in A1 interval | recall in A1 interval |
|---|---|---|---|---|---|---|---|---|
| without_a1 / none | 0.129 ± 0.026 | 0.185 ± 0.014 | 0.220 ± 0.027 | 0.0503 ± 0.0190 | 0.821 ± 0.024 | 44.5 ± 28.5 | – | – |
| without_a1 / rate | 0.128 ± 0.026 | 0.185 ± 0.014 | 0.220 ± 0.027 | 0.0485 ± 0.0193 | 0.822 ± 0.025 | 44.9 ± 28.2 | – | – |
| without_a1 / floor | 0.126 ± 0.031 | 0.184 ± 0.016 | 0.221 ± 0.029 | 0.0519 ± 0.0173 | 0.821 ± 0.024 | 46.3 ± 26.7 | – | – |
| without_a1 / dual | 0.234 ± 0.104 | 0.380 ± 0.164 | 0.373 ± 0.046 | 0.1305 ± 0.0133 | 0.770 ± 0.027 | 44.5 ± 28.5 | – | – |
| without_a1 / all | 0.234 ± 0.104 | 0.380 ± 0.164 | 0.373 ± 0.046 | 0.1306 ± 0.0134 | 0.770 ± 0.026 | 46.8 ± 26.3 | – | – |
| with_a1 / none | 0.244 ± 0.045 | 0.278 ± 0.053 | 0.248 ± 0.029 | 0.0509 ± 0.0201 | 0.898 ± 0.033 | 43.3 ± 28.2 | 44.8 ± 28.3 | 0.180 ± 0.098 |
| with_a1 / rate | 0.234 ± 0.038 | 0.266 ± 0.044 | 0.244 ± 0.021 | 0.0491 ± 0.0208 | 0.899 ± 0.033 | 43.3 ± 28.2 | 45.1 ± 28.0 | 0.173 ± 0.086 |
| with_a1 / floor | 0.226 ± 0.047 | 0.268 ± 0.050 | 0.243 ± 0.038 | 0.0526 ± 0.0184 | 0.897 ± 0.031 | 45.4 ± 26.3 | 46.8 ± 26.3 | 0.172 ± 0.107 |
| with_a1 / dual | 0.271 ± 0.130 | 0.405 ± 0.177 | 0.367 ± 0.062 | 0.1253 ± 0.0040 | 0.820 ± 0.027 | 43.3 ± 28.2 | 44.8 ± 28.3 | 0.210 ± 0.205 |
| with_a1 / all | 0.272 ± 0.131 | 0.406 ± 0.178 | 0.368 ± 0.062 | 0.1254 ± 0.0042 | 0.821 ± 0.027 | 45.4 ± 26.3 | 47.2 ± 26.0 | 0.212 ± 0.205 |

| budget | two-tier recall | HGB recall (all windows) | LR-landscape recall | median ‖Δa‖∞ | p90 ‖Δa‖∞ | median ‖ΔL1‖∞ | max ‖ΔL1‖∞ | frac. ‖ΔL1‖∞ ≤ ‖Δa‖∞ | frac. certified at measured ‖Δa‖∞ |
|---|---|---|---|---|---|---|---|---|---|
| 0 % | 0.435 ± 0.066 | 0.537 ± 0.073 | 0.412 ± 0.083 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.000 ± 0.000 | 0.412 ± 0.083 |
| 1 % | 0.456 ± 0.072 | 0.612 ± 0.092 | 0.421 ± 0.098 | 0.0593 ± 0.0143 | 0.8849 ± 0.1441 | 0.0018 ± 0.0005 | 0.0609 ± 0.0316 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 5 % | 0.453 ± 0.106 | 0.644 ± 0.106 | 0.432 ± 0.185 | 0.2261 ± 0.0389 | 1.7399 ± 0.1465 | 0.0076 ± 0.0014 | 0.0902 ± 0.0043 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 10 % | 0.446 ± 0.127 | 0.635 ± 0.144 | 0.418 ± 0.203 | 0.3992 ± 0.0564 | 2.0589 ± 0.1167 | 0.0118 ± 0.0019 | 0.0895 ± 0.0092 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 20 % | 0.434 ± 0.137 | 0.631 ± 0.175 | 0.388 ± 0.200 | 0.6644 ± 0.0843 | 2.3193 ± 0.0894 | 0.0199 ± 0.0032 | 0.1020 ± 0.0107 | 1.000 ± 0.000 | 0.000 ± 0.000 |

| ε | certified accuracy |
|---|---|
| 0 | 0.675 ± 0.080 |
| 0.0001 | 0.049 ± 0.073 |
| 0.0002 | 0.017 ± 0.026 |
| 0.0005 | 0.006 ± 0.009 |
| 0.001 | 0.003 ± 0.006 |
| 0.002 | 0.000 ± 0.000 |
| 0.005 | 0.000 ± 0.000 |
| 0.01 | 0.000 ± 0.000 |
| 0.02 | 0.000 ± 0.000 |
| 0.05 | 0.000 ± 0.000 |
| 0.1 | 0.000 ± 0.000 |

| clean metric (test windows, binary) | value |
|---|---|
| lr_accuracy | 0.6753 ± 0.0800 |
| lr_balanced_accuracy | 0.5877 ± 0.0858 |
| lr_f1 | 0.3949 ± 0.1231 |
| lr_recall | 0.4122 ± 0.0832 |
| lr_fpr | 0.2368 ± 0.0906 |
| hgb_accuracy | 0.8661 ± 0.0251 |
| hgb_balanced_accuracy | 0.7565 ± 0.0430 |
| hgb_f1 | 0.6645 ± 0.0807 |
| w_l1 | 170820.4276 ± 128683.7885 |
| median_cert_radius_correct | 0.0000 ± 0.0000 |

A1 against the heuristic window

| data / defence | recall C (steps) | recall C first 10 min | recall all attack steps | FPR | AUROC C vs normal | mean ŵ in C | mean ŵ in A1 interval | recall in A1 interval |
|---|---|---|---|---|---|---|---|---|
| without_a1 / none | 0.154 ± 0.041 | 0.158 ± 0.035 | 0.203 ± 0.028 | 0.0274 ± 0.0078 | 0.829 ± 0.015 | 12.4 ± 0.4 | – | – |
| without_a1 / rate | 0.110 ± 0.026 | 0.134 ± 0.025 | 0.184 ± 0.025 | 0.0236 ± 0.0054 | 0.846 ± 0.024 | 20.0 ± 3.6 | – | – |
| without_a1 / floor | 0.155 ± 0.041 | 0.186 ± 0.045 | 0.219 ± 0.017 | 0.0408 ± 0.0068 | 0.824 ± 0.015 | 30.6 ± 0.5 | – | – |
| without_a1 / dual | 0.229 ± 0.081 | 0.352 ± 0.158 | 0.369 ± 0.052 | 0.1269 ± 0.0126 | 0.781 ± 0.022 | 12.4 ± 0.4 | – | – |
| without_a1 / all | 0.205 ± 0.091 | 0.325 ± 0.146 | 0.358 ± 0.043 | 0.1216 ± 0.0123 | 0.783 ± 0.018 | 36.1 ± 3.8 | – | – |
| with_a1 / none | 0.299 ± 0.098 | 0.309 ± 0.111 | 0.249 ± 0.056 | 0.0278 ± 0.0075 | 0.910 ± 0.004 | 11.2 ± 0.1 | 12.4 ± 0.8 | 0.221 ± 0.088 |
| with_a1 / rate | 0.186 ± 0.050 | 0.193 ± 0.045 | 0.203 ± 0.044 | 0.0234 ± 0.0052 | 0.909 ± 0.007 | 11.3 ± 0.2 | 17.6 ± 2.4 | 0.157 ± 0.081 |
| with_a1 / floor | 0.261 ± 0.082 | 0.292 ± 0.095 | 0.249 ± 0.046 | 0.0409 ± 0.0049 | 0.903 ± 0.009 | 30.0 ± 0.0 | 30.4 ± 0.2 | 0.197 ± 0.098 |
| with_a1 / dual | 0.301 ± 0.107 | 0.409 ± 0.166 | 0.381 ± 0.060 | 0.1224 ± 0.0074 | 0.828 ± 0.024 | 11.2 ± 0.1 | 12.4 ± 0.8 | 0.261 ± 0.157 |
| with_a1 / all | 0.239 ± 0.113 | 0.351 ± 0.152 | 0.354 ± 0.059 | 0.1169 ± 0.0037 | 0.827 ± 0.025 | 30.0 ± 0.0 | 33.7 ± 2.3 | 0.212 ± 0.181 |

| certified LR | accuracy | balanced acc. | ‖w‖₁ | cert. acc. ε=0.0001 | cert. acc. ε=0.0002 | cert. acc. ε=0.0005 | cert. acc. ε=0.001 | cert. acc. ε=0.002 | cert. acc. ε=0.005 | cert. acc. ε=0.01 | cert. acc. ε=0.02 | cert. acc. ε=0.05 | cert. acc. ε=0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| std_l2_C1 | 0.675 ± 0.080 | 0.588 ± 0.086 | 170820.4 ± 128683.8 | 0.049 ± 0.073 | 0.017 ± 0.026 | 0.006 ± 0.009 | 0.003 ± 0.006 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| raw_l2_C1 | 0.646 ± 0.118 | 0.528 ± 0.078 | 17.7 ± 2.9 | 0.621 ± 0.102 | 0.606 ± 0.096 | 0.558 ± 0.086 | 0.490 ± 0.108 | 0.139 ± 0.078 | 0.009 ± 0.008 | 0.004 ± 0.004 | 0.000 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| raw_l2_C100 | 0.579 ± 0.055 | 0.531 ± 0.061 | 472.0 ± 72.4 | 0.552 ± 0.044 | 0.527 ± 0.030 | 0.424 ± 0.019 | 0.211 ± 0.065 | 0.032 ± 0.003 | 0.005 ± 0.006 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| raw_l1_C100 | 0.658 ± 0.074 | 0.587 ± 0.089 | 5256.3 ± 2166.7 | 0.465 ± 0.039 | 0.257 ± 0.063 | 0.061 ± 0.020 | 0.017 ± 0.008 | 0.006 ± 0.009 | 0.001 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## E8 (HAI 23.05, real data)

| method | AUROC | AUPRC | F1@val-thr | P | R | best-F1 (oracle) | point FPR | event recall (14 events) | mean delay [s] | mean ŵ [s] | within-seed sd ŵ | ŵ attack | ŵ normal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| meta | 0.769 ± 0.003 | 0.308 ± 0.002 | 0.296 ± 0.004 | 0.613 ± 0.019 | 0.195 ± 0.002 | 0.369 ± 0.007 | 0.0072 ± 0.0005 | 1.000 ± 0.000 | 42.1 ± 5.8 | 56.6 ± 0.9 | 8.9 ± 0.8 | 62.0 ± 1.0 | 56.3 ± 0.9 |
| nometa | 0.770 ± 0.002 | 0.308 ± 0.001 | 0.295 ± 0.005 | 0.613 ± 0.019 | 0.194 ± 0.003 | 0.370 ± 0.007 | 0.0072 ± 0.0005 | 1.000 ± 0.000 | 42.4 ± 5.5 | 59.2 ± 1.1 | 9.1 ± 1.0 | 64.8 ± 0.5 | 58.9 ± 1.1 |
| heuristic | 0.696 ± 0.007 | 0.229 ± 0.006 | 0.217 ± 0.004 | 0.549 ± 0.023 | 0.135 ± 0.003 | 0.279 ± 0.006 | 0.0065 ± 0.0006 | 1.000 ± 0.000 | 31.8 ± 1.6 | 99.2 ± 0.9 | 62.5 ± 0.2 | 73.0 ± 3.9 | 100.8 ± 0.7 |
| fixed25 | 0.757 ± 0.005 | 0.296 ± 0.006 | 0.286 ± 0.008 | 0.556 ± 0.010 | 0.192 ± 0.006 | 0.349 ± 0.005 | 0.0090 ± 0.0001 | 1.000 ± 0.000 | 19.3 ± 0.4 | 25.0 ± 0.0 | 0.0 ± 0.0 | 25.0 ± 0.0 | 25.0 ± 0.0 |
| fixed100 | 0.775 ± 0.002 | 0.303 ± 0.006 | 0.271 ± 0.011 | 0.604 ± 0.023 | 0.175 ± 0.007 | 0.369 ± 0.003 | 0.0067 ± 0.0004 | 1.000 ± 0.000 | 49.2 ± 2.1 | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| fixed200 | 0.767 ± 0.001 | 0.273 ± 0.012 | 0.233 ± 0.012 | 0.516 ± 0.015 | 0.150 ± 0.009 | 0.353 ± 0.013 | 0.0082 ± 0.0004 | 1.000 ± 0.000 | 44.9 ± 10.3 | 200.0 ± 0.0 | 0.0 ± 0.0 | 200.0 ± 0.0 | 200.0 ± 0.0 |
| pca (single run) | 0.867 | 0.628 | 0.399 | 0.277 | 0.715 | 0.659 | 0.1091 | 0.929 | 24.5 | – | – | – | – |
| iforest (single run) | 0.788 | 0.214 | 0.060 | 0.370 | 0.033 | 0.298 | 0.0032 | 0.143 | 86.0 | – | – | – | – |

train 280800 s, test 54000 s, tags kept 66/86, test attack fraction 0.0552, events 14; dropped: P1_PIT01_HH, P1_PP01AD, P1_PP01AR, P1_PP01BD, P1_PP01BR, P1_PP02D, P1_PP02R, P1_SOL01D, P1_SOL03D, P1_STSP, P2_Emerg, P2_OnOff, P2_RTR, P2_TripEx, P2_VTR01, P2_VTR02, P2_VTR03, P2_VTR04, P3_LH01, P3_LL01


## R3 FINAL — sealed final seeds 3–7 (each used once) and HAI test2

Protocol: FROZEN_CONFIG.json (T2, T1, T1_hai_models; addenda T2.refined_all_coupling = all_fix2,
T2.technical_failure_policy = CP guard). Means over seeds 3–7; paired bootstrap 95 % CIs over seeds (n = 5,
10000 resamples; with 5 seeds the CIs are optimistic). Sources: results/r3_t2.json, results/r3_t1.json,
ROUNDS_T2.md, ROUNDS_T1.md, DEVIATIONS.md (T1-16…T1-19, T2-1…T2-8).

### T2 cascade (testbed, seeds 3–7)

| variant | F1 (sd) | FPR (a) | FPR (b) outside spans | maint. FPR | recall A/B/C/D | campaigns | Tier-2 load |
|---|---|---|---|---|---|---|---|
| original | 0.548 (0.076) | 0.052 | 0.0433 | 0.0134 | 0.69/0.11/0.78/0.24 | 0.975 | 0.35 |
| original_single | 0.580 (0.110) | 0.120 | 0.1121 | 0.0134 | 0.69/0.34/0.80/0.40 | 1.000 | 1.00 |
| refined_t2 | 0.728 (0.063) | 0.034 | 0.0124 | 0.0132 | 0.83/0.48/0.83/0.25 | 1.000 | 0.69 |
| refined_t2_single | 0.720 (0.076) | 0.030 | 0.0116 | 0.0115 | 0.80/0.48/0.81/0.22 | 1.000 | 1.00 |
| refined_all | 0.776 (0.040) | 0.017 | 0.0076 | 0.0019 | 0.84/0.55/0.79/0.45 | 1.000 | 0.79 |
| refined_all_single | 0.779 (0.042) | 0.014 | 0.0078 | 0.0000 | 0.83/0.56/0.78/0.41 | 1.000 | 1.00 |
| abl_cascade_only | 0.584 (0.107) | 0.124 | 0.1118 | 0.0150 | 0.72/0.33/0.83/0.42 | 0.975 | 0.72 |
| abl_features_only | 0.603 (0.088) | 0.016 | 0.0063 | 0.0115 | 0.80/0.14/0.77/0.16 | 1.000 | 0.35 |
| abl_original_rank | 0.677 (0.120) | 0.035 | 0.0153 | 0.0089 | 0.69/0.38/0.83/0.41 | 0.975 | 0.67 |

original = E3 (KC-a, original features, q90 gate); refined_t2 = KC-b + polling-conformance v2 features, fixed CP rank R = 4 (poll2_R4; abl_original_rank = same with the
original O5 R* rank criterion);
refined_all = refined_t2 with the Tier-1 input of the refined T1 (all_fix2: fixed w = 2); *_single = Tier 2 on every window.
Campaigns without stage A (4 seeds; seed 5 has none, DEVIATIONS T2-8): recall E3 0.36, refined_t2 0.55, refined_all 0.59.

Paired differences (key A_vs_B = A − B; delay = mean campaign detection delay):

| pair | ΔF1 | ΔFPR (a) | ΔFPR (b) | Δmaint. FPR | Δrecall B | Δrecall D | Δdelay [min] | Δload |
|---|---|---|---|---|---|---|---|---|
| refined_t2_vs_original | +0.179 [+0.133, +0.225] | -0.018 [-0.089, +0.027] | -0.031 [-0.098, +0.010] | -0.0002 [-0.0056, +0.0050] | +0.37 [+0.32, +0.42] | +0.00 [-0.08, +0.08] | -5.0 [-12.2, +1.1] | +0.33 [+0.30, +0.38] |
| refined_all_vs_original | +0.228 [+0.187, +0.276] | -0.035 [-0.115, +0.009] | -0.036 [-0.113, +0.005] | -0.0115 [-0.0214, -0.0017] | +0.44 [+0.37, +0.50] | +0.20 [+0.08, +0.33] | -7.5 [-14.9, -1.8] | +0.44 [+0.34, +0.52] |
| refined_all_vs_refined_t2 | +0.048 [+0.016, +0.085] | -0.017 [-0.033, -0.000] | -0.005 [-0.019, +0.009] | -0.0113 [-0.0193, -0.0033] | +0.07 [-0.00, +0.13] | +0.20 [+0.03, +0.38] | -3.2 [-6.6, -0.6] | +0.10 [+0.02, +0.19] |
| refined_t2_single_vs_original_single | +0.139 [+0.044, +0.215] | -0.089 [-0.196, +0.010] | -0.101 [-0.203, -0.003] | -0.0019 [-0.0056, +0.0000] | +0.15 [+0.05, +0.24] | -0.19 [-0.39, -0.02] | -1.0 [-4.8, +3.2] | +0.00 [+0.00, +0.00] |
| abl_cascade_only_vs_original | +0.036 [-0.021, +0.081] | +0.072 [+0.012, +0.144] | +0.068 [+0.006, +0.148] | +0.0017 [+0.0000, +0.0050] | +0.22 [+0.10, +0.34] | +0.17 [+0.07, +0.30] | -0.3 [-0.8, +0.0] | +0.37 [+0.29, +0.47] |
| abl_features_only_vs_original | +0.054 [+0.014, +0.096] | -0.036 [-0.106, +0.005] | -0.037 [-0.105, +0.001] | -0.0019 [-0.0056, +0.0000] | +0.03 [+0.01, +0.06] | -0.08 [-0.15, -0.00] | -5.0 [-12.2, +1.1] | +0.00 [+0.00, +0.00] |
| refined_t2_vs_abl_original_rank | +0.051 [-0.004, +0.109] | -0.001 [-0.019, +0.012] | -0.003 [-0.016, +0.005] | +0.0043 [+0.0000, +0.0128] | +0.10 [-0.02, +0.22] | -0.17 [-0.35, -0.01] | -4.8 [-11.7, +1.1] | +0.01 [-0.04, +0.06] |
| refined_t2_vs_refined_t2_single | +0.008 [-0.013, +0.029] | +0.003 [+0.001, +0.007] | +0.001 [-0.001, +0.003] | +0.0017 [+0.0000, +0.0050] | -0.00 [-0.05, +0.04] | +0.03 [+0.01, +0.06] | +1.9 [+0.2, +4.0] | -0.31 [-0.43, -0.19] |

Notes: refined_all on seed 5 has FPR (b) 0.0156 (> 1 %). After R3, E3 fails on seed 6 (FPR (b) 0.19) and
E3 single on seeds 5 and 6; the dev-test warning about R3 (refined variants) reversed on the final seeds →
seed-dependent fragility in every variant, not measurable on validation. CP guard: 0 refits in all frozen
final pipelines; 5 refits in the supplementary cpl_o4r build (seed 6, ranks 8–12).

### Certificate (PointGuard-style subsampling, seeds 3–7; the 'development seeds' note inside r3_t2_cert.json is stale)

| k | clean recall | clean FPR | certified recall r = 5 / 20 / 50 / 100 / 200 | ms per window |
|---|---|---|---|---|
| 16 | 0.359 | 0.198 (sd 0.20) | 0.318 / 0.298 / 0.262 / 0.192 / 0.112 | 26.4 |
| 64 | 0.448 | 0.164 (sd 0.19) | 0.398 / 0.314 / 0.151 / 0.059 / 0.000 | 31.2 |
| 256 | 0.461 | 0.076 (sd 0.04) | 0.380 / 0.067 / 0.000 / 0.000 / 0.000 | 48.5 |

The certificate covers a separate smoothed HGB, not the deployed cascade; its clean FPR is high and unstable
(0.35 on seed 4, 0.48 on seed 7). Under the A2 insertion attack the E3 cascade recall on the same windows is
0.43–0.50 (rises with r).

### Latency (exclusive, seed-0 models, frozen script)

Tier 1 29.0 ms; polling update 0.43 ms; Tier 2 per window sent 40.1 (E3) / 40.2 ms (refined); fraction sent 0.35 / 0.69 → end-to-end 43.1 ms (E3) vs 57.0 ms (refined_t2)
per 1-min window; refined single tier 69.6 ms. refined_all: see post hoc latency below.

### Alignment (post hoc, DEVIATIONS T1-19 / T2-7)

Tier-1 score k is the error of predicting X[k+1] but was aligned to label k (10 s look-ahead). Causal shift by one
step: T1 metrics change ≤ 0.003; T2 |ΔF1| ≤ 0.002, |ΔFPR| ≤ 0.0006, |Δload| ≤ 0.003, Δdelay ≤ 0.03 min; no
comparison changes. Frozen numbers stay primary. The frozen detection delays are optimistic by up to 10 s; the
end-to-end decision time includes a 10 s data wait; compute latency, polling features and certificate unaffected.

### T1 (testbed, seeds 3–7)

| variant | AUROC | AUPRC | F1 | FPR | FPR after R3 | mean ŵ | delay [min] |
|---|---|---|---|---|---|---|---|
| meta | 0.698 | 0.503 | 0.327 | 0.050 | 0.046 | 50.3 | 9.4 |
| nometa | 0.700 | 0.500 | 0.342 | 0.057 | 0.054 | 64.8 | 9.4 |
| heuristic | 0.716 | 0.557 | 0.314 | 0.022 | 0.018 | 27.3 | 9.4 |
| fixed2 | 0.695 | 0.563 | 0.341 | 0.013 | 0.011 | 2.0 | 9.4 |
| fixed10 | 0.716 | 0.558 | 0.319 | 0.022 | 0.019 | 10.0 | 9.4 |
| fixed25 | 0.709 | 0.529 | 0.317 | 0.034 | 0.030 | 25.0 | 9.4 |
| fixed100 | 0.692 | 0.476 | 0.352 | 0.082 | 0.078 | 100.0 | 9.4 |
| fixed200 | 0.701 | 0.481 | 0.415 | 0.124 | 0.123 | 200.0 | 9.4 |
| ac | 0.715 | 0.557 | 0.320 | 0.022 | 0.019 | 10.4 | 9.4 |

meta = original O4 (E2 procedure); ac = refined O4 (a+c); fixed2 = pre-registered primary refined Tier 1.

| pair (A_vs_B = A − B) | ΔAUROC | ΔAUPRC | ΔF1 | ΔFPR |
|---|---|---|---|---|
| ac_vs_meta | +0.017 [+0.006, +0.029] | +0.053 [+0.030, +0.078] | -0.007 [-0.031, +0.016] | -0.028 [-0.044, -0.013] |
| ac_vs_heuristic | -0.001 [-0.007, +0.003] | -0.000 [-0.008, +0.005] | +0.006 [-0.001, +0.013] | -0.000 [-0.001, +0.002] |
| ac_vs_fixed2 | +0.020 [+0.012, +0.029] | -0.006 [-0.020, +0.007] | -0.021 [-0.030, -0.013] | +0.008 [+0.006, +0.010] |
| fixed2_vs_meta | -0.003 [-0.022, +0.016] | +0.059 [+0.032, +0.088] | +0.015 [-0.003, +0.032] | -0.036 [-0.051, -0.024] |
| fixed2_vs_heuristic | -0.022 [-0.031, -0.012] | +0.006 [-0.003, +0.016] | +0.027 [+0.022, +0.033] | -0.008 [-0.010, -0.007] |
| heuristic_vs_meta | +0.019 [+0.009, +0.031] | +0.054 [+0.031, +0.077] | -0.013 [-0.032, +0.003] | -0.028 [-0.043, -0.014] |

All variants detect all 40 test campaigns (≈ 9.4 min mean delay). a+c learns a near-constant window
(≈ 10, within-seed sd 0.7) and equals fixed 10 / heuristic; fixed 2 has the lowest FPR and the best F1 among the low-FPR variants (fixed 200 reaches F1 0.415 at FPR 0.124) but its AUPRC
lead (+0.050 on validation) is not significant on the final seeds and its AUROC is lower (later stages).
Diagnosis: O4's next-step loss prefers long windows (0.089 at w = 2 vs 0.051 at w = 25) while detection prefers
short ones; even a hindsight loss-optimal schedule gains ≤ +0.022 AUPRC (label-oracle +0.227).

### HAI 23.05 test2 (real data, one run; GRU rows = mean over seeds 0–2)

| variant | AUROC | AUPRC | event recall (chance) | event F1 | false segments/h | FPR |
|---|---|---|---|---|---|---|
| pca_plain | 0.681 | 0.262 | 0.53 (0.25) | 0.257 | 1.35 | 0.162 |
| h2_pca_softwin_W1800 | 0.602 | 0.117 | 0.34 (0.10) | 0.192 | 1.48 | 0.003 |
| h3_pca_softwin_refined_o4 | 0.548 | 0.068 | 0.71 (0.55) | 0.121 | 12.63 | 0.017 |
| e8_gru_meta | 0.724 | 0.306 | 0.54 (0.25) | 0.151 | 4.21 | 0.011 |
| h1_gru_meta_top3 | 0.718 | 0.301 | 0.61 (0.32) | 0.142 | 5.97 | 0.011 |
| h4_gru_refined_o4 | 0.718 | 0.295 | 0.69 (0.37) | 0.135 | 7.36 | 0.010 |
| iforest | 0.644 | 0.132 | 0.37 (0.19) | 0.186 | 2.51 | 0.038 |

H4 (refined O4) − E8 (original O4): negative on every seed (ΔAUROC −0.005, ΔAUPRC −0.011, Δevent F1 −0.016,
Δfalse segments/h +3.2); H2's test1 gain did not transfer; segment precision ≤ 0.17 for all → no variant is
operationally useful at event level on test2. IF baseline: DEVIATIONS T1-16 (separate one-shot script).

### R4 sealed benign stress test — Tier 1 (seeds 3–7, paired standard → R4)

Spec: protocol/R4_spec.md (sha256 d5b8b093…, committed before R2); implementation: protocol/IMPLEMENTATION.md.
From t4 = 102.5 h: HMI path jitter ×4 / 70 ms spacing / 10–45 ms latency, a new benign historian client, three
in-range chlorine set-point writes; all normal. Datasets identical before t4. Source: results/r4_t1.json, ROUNDS_T1.md §5.
R4 window for T1 = [t4 − 1 step, end) because of the one-step offset (DEVIATIONS T1-18).

| variant | FPR in R4 window std → R4 (Δ, CI) | test FPR std → R4 | AUPRC std → R4 (Δ, CI) | AUROC std → R4 | precision Δ | ŵ in R4 window |
|---|---|---|---|---|---|---|
| fixed2 | 0.015 → 0.133 (+0.119 [+0.052, +0.223]) | 0.013 → 0.057 | 0.563 → 0.507 (-0.056 [-0.068, -0.040]) | 0.695 → 0.661 | -0.20 [-0.26, -0.15] | 2.0 → 2.0 |
| ac | 0.025 → 0.157 (+0.132 [+0.070, +0.245]) | 0.022 → 0.070 | 0.557 → 0.490 (-0.067 [-0.078, -0.049]) | 0.715 → 0.670 | -0.18 [-0.23, -0.15] | 10.2 → 10.2 |
| heuristic | 0.024 → 0.146 (+0.122 [+0.057, +0.234]) | 0.022 → 0.066 | 0.557 → 0.491 (-0.066 [-0.075, -0.052]) | 0.716 → 0.671 | -0.17 [-0.21, -0.13] | 13.9 → 11.5 |
| fixed10 | 0.024 → 0.154 (+0.130 [+0.068, +0.242]) | 0.022 → 0.069 | 0.558 → 0.491 (-0.067 [-0.078, -0.050]) | 0.716 → 0.671 | -0.18 [-0.22, -0.15] | 10.0 → 10.0 |
| meta | 0.056 → 0.180 (+0.124 [+0.057, +0.235]) | 0.050 → 0.095 | 0.503 → 0.458 (-0.045 [-0.059, -0.034]) | 0.698 → 0.658 | -0.11 [-0.17, -0.07] | 48.8 → 45.5 |
| fixed100 | 0.090 → 0.162 (+0.072 [+0.036, +0.118]) | 0.082 → 0.108 | 0.476 → 0.449 (-0.027 [-0.032, -0.019]) | 0.692 → 0.661 | -0.05 [-0.06, -0.03] | 100.0 → 100.0 |
| fixed200 | 0.144 → 0.200 (+0.056 [+0.024, +0.099]) | 0.124 → 0.144 | 0.481 → 0.466 (-0.016 [-0.021, -0.009]) | 0.701 → 0.680 | -0.02 [-0.04, -0.01] | 200.0 → 200.0 |

No Tier-1 variant is robust to R4 (FPR in the window ×9.2 fixed 2, ×6.0–6.4 a+c / heuristic / fixed 10, ×3.2 O4 meta,
×1.4–1.8 fixed 100/200 – the long windows already sit at FPR 0.09–0.14 without R4); the adaptive windows do not react (a+c stays ≈ 10);
differences between variants in the R4 effect are not significant except a+c slightly worse than the heuristic
(+0.010 [+0.003, +0.020]). The rise is not maintenance (fixed 2 outside R2 maintenance: 0.011 → 0.132). Seed 6 is the
worst for every variant. Recall/F1/delay gains under R4 are artefacts of the alarm flood (precision falls).

### R4 — Tier 2 / cascade (seeds 3–7, paired standard → R4; frozen guarded pipelines, 0 CP refits)

Pre-t4 inputs, Tier-1 scores, thresholds, probabilities and alarms bit-identical (max |Δ| = 0). R4 window = windows with
step ≥ t4/STEP − 1 (as T1). Source: results/r4_t2.json, ROUNDS_T2.md 'R4 stress test', r4_t2_polling_diag.json.

| variant | FPR (b) in R4 window std → R4 (Δ, CI) | FPR (a) R4 window std → R4 | Tier-2 load in window | F1 whole test std → R4 (Δ, CI) | recall A/B/C/D whole test R4 |
|---|---|---|---|---|---|
| original | 0.056 → 0.666 (+0.609 [+0.348, +0.829]) | 0.064 → 0.674 | 0.41 → 0.92 | 0.548 → 0.463 (-0.085 [-0.138, -0.021]) | 0.78/0.25/0.83/0.40 |
| original_single | 0.121 → 0.723 (+0.602 [+0.332, +0.868]) | 0.129 → 0.724 | 1.00 → 1.00 | 0.580 → 0.480 (-0.101 [-0.168, -0.036]) | 0.78/0.40/0.84/0.53 |
| refined_t2 | 0.019 → 0.113 (+0.094 [+0.006, +0.175]) | 0.040 → 0.109 | 0.75 → 0.96 | 0.728 → 0.584 (-0.144 [-0.181, -0.106]) | 0.77/0.38/0.56/0.24 |
| refined_t2_single | 0.019 → 0.089 (+0.071 [+0.003, +0.138]) | 0.037 → 0.086 | 1.00 → 1.00 | 0.720 → 0.577 (-0.142 [-0.172, -0.113]) | 0.74/0.36/0.55/0.22 |
| refined_all | 0.006 → 0.090 (+0.084 [+0.008, +0.172]) | 0.015 → 0.090 | 0.83 → 0.98 | 0.776 → 0.681 (-0.095 [-0.111, -0.080]) | 0.85/0.42/0.67/0.43 |
| refined_all_single | 0.007 → 0.073 (+0.066 [+0.002, +0.134]) | 0.012 → 0.073 | 1.00 → 1.00 | 0.779 → 0.683 (-0.096 [-0.116, -0.080]) | 0.84/0.43/0.66/0.40 |

R4 breaks every frozen T2 variant, the cascade included. refined_all per seed in the R4 window (FPR b): 0.004, 0.25, 0.018,
0.025, 0.15 (fails on 2/5); E3 fails on all 5 (0.11–0.91). The refined variants fail far less than E3 (refined_all − E3 under
R4: −0.58 [−0.78, −0.21]) but stay far above 1 %. Inside the window the refined variants lose recall (masking): refined_all
stage B 0.57 → 0.20, C 0.77 → 0.52; refined_t2 B 0.52 → 0.15, C 0.86 → 0.21. Campaigns starting after t4 (15):
refined_all 15/15 (delay +4.4 min [−0.6, +13.9]); refined_t2 misses 2/15 (+17.7 min); E3 15/15 only because it alarms
almost everywhere. Tier 2 makes the false alarms: refined_all FPR (b) in window, only T2 sees R4 0.087, only T1 0.008,
both 0.090 (E3 needs both: 0.12 / 0.17 / 0.67). Under R4 the KC-b cascade is slightly worse than its own single tier
(+0.024 refined_t2, +0.017 refined_all; CIs > 0). Causal one-step shift: within ±0.003.
Mechanism (post hoc diagnostic): HMI requests on keys still classed periodic fall 0.999 → 0.55 (PLC 2, jitter ×4 alone:
post-R3 period 1.6 s, σ ≈ 0.6 s → MAD/median at the 0.25 limit) and → 0.27 on PLC 1/3 (historian shares HMI keys; the key
has no source). Off-grid features do not fire (off-grid share 0). The non-periodic request rate exceeds the train q99.5 in
99.8 % of R4 windows (0.7 % standard). Counterfactual block revert (refined_all): nonperiodic_rate only 0.090 → 0.037, CP
block → 0.042; for refined_t2 and E3 the CP block dominates; attribution not additive. v2 does what it was designed for
(benign jitter is not read as extra reads), but R4 pushes non-periodic-rate and CP features out of their training range.

### Latency of refined_all (post hoc, exclusive, idle machine)

Tier 2 (w = 2 graphs) 39.5 ms per window sent; refined Tier 1 (fixed window, no policy) 28.4 ms; refined_all end to end
60.1 ms per 1-min window (single tier 68.3 ms); refined_t2 in the same session 57.6 ms.



### Post hoc feature ablation on final seeds 3–7 (DEVIATIONS T2-9; results/r3_t2_ablation_posthoc.json)

Only the Tier-2 HGB is retrained on the reduced feature set; CP calibration, rank 4, Tier-1 scores, gate thresholds and
the KC-b parameters stay frozen (cascade not re-tuned). Features: full 525, no_topo 20, no_poll 519. Δ = ablation − full.

| ablation | F1 full → abl. (Δ, CI) | FPR (b) full → abl. (Δ, CI) | seeds with higher FPR (b) |
|---|---|---|---|
| refined_all no_poll | 0.776 → 0.574 (−0.202 [−0.282, −0.126]) | 0.0076 → 0.292 (+0.284 [+0.108, +0.460]) | 5/5 |
| refined_all no_topo | 0.776 → 0.758 (−0.019 [−0.053, +0.005]) | 0.0076 → 0.029 (+0.021 [+0.002, +0.056]) | 4/5 |
| refined_t2 no_poll | 0.728 → 0.616 (−0.112 [−0.179, −0.060]) | 0.012 → 0.167 (+0.155 [+0.057, +0.263]) | 5/5 |
| refined_t2 no_topo | 0.728 → 0.703 (−0.025 [−0.053, +0.003]) | 0.012 → 0.040 (+0.027 [+0.013, +0.044]) | 5/5 |

The polling-conformance v2 features carry most of the false-alarm control (recall C/D rise without them only because the
detector alarms more). They do NOT carry the stage-B gain: refined_all stage-B recall is 0.53 without them vs 0.55 with them;
the stage-B gain comes from the combination (AB-features 0.14, AB-cascade 0.33, R-T2 0.48, R-all 0.55). Persistent homology lowers FPR (b) by ≈ 2 percentage points but does not measurably raise F1: a
20-feature detector (rates + CP rank 4 + polling) is within 0.02 F1 of the 525-feature one. Caveat: the cascade was not
re-tuned. Single-tier ablation (post hoc, r3_t2_ablation_single_posthoc.json, no gate): refined_all_single no_poll ΔF1
−0.201 [−0.284, −0.123], ΔFPR (b) +0.280 [+0.104, +0.456]; no_topo −0.017 [−0.049, +0.006] / +0.020 [+0.001, +0.055];
refined_t2_single no_poll −0.100 / +0.140; no_topo −0.019 / +0.024. Gate re-opening explains only ≈ 1 % of the no_poll FPR
effect for refined_all (≈ 10 % for refined_t2) – the effect is a feature effect. A2 vs refined_all: NOT run
(the refined detector has never been attacked – stated limitation; periodic-read mimicry evades polling v2 by construction).
