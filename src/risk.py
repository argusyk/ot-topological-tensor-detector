"""Online threat / risk tensor (C3): stage detections of the two-tier detector update the threat-probability
mode of an O2-style threat tensor; risk is computed with the corrected protection factor (1 - P) and, for
comparison, in the original multiplicative O2 form R*T*V*P.  All coefficients below are ILLUSTRATIVE
(chosen by us for the synthetic plant), not calibrated on a real asset inventory.

  resources r   : PLC1 tank, PLC2 chlorine dosing, PLC3 pressure, SCADA/HMI
  threat types m: UA unauthorised access, VE vulnerability exploitation, UC unauthorised command,
                  MW malware, DoS denial of service
  stage -> threat map (M[s, m]): A recon -> UA .6 / VE .4; B collection -> UA 1; C manipulation -> UC .8 / MW .2;
                  D impair -> DoS 1
  evidence      : q_m(t) = gate(t) * sum_s P^(s | window t) M[s, m]   (calibrated stage posteriors)
                  S_m(t) = gamma S_m(t-1) - log(1 - 0.99 q_m(t)),  gamma = exp(-dt / tau)
                  p_m(t) = 1 - (1 - p0) exp(-S_m(t))                   (evidence accumulation with forgetting)
  threat tensor : T[m, r](t) = p_m(t) * crit_m * scope[m, r]
  protection    : P_m(t) = P0_m (1 - delta * p_DoS(t))    (DoS / listen-only degrades monitoring & operator view)
  risk          : RS_corr(t) = sum_{m,r} R_r T[m,r] V_m (1 - P_m) / Z ;  RS_orig(t) = sum R_r T V P / Z
  O1 threat vector component (cyber): theta(t) = 1 - prod_m (1 - p_m(t)).
"""
from __future__ import annotations

import numpy as np

THREATS = ["UA", "VE", "UC", "MW", "DoS"]
RESOURCES = ["PLC1_tank", "PLC2_chlorine", "PLC3_pressure", "SCADA_HMI"]
R_IMPORTANCE = np.array([0.8, 0.9, 0.7, 0.6])
CRIT = np.array([0.5, 0.6, 0.9, 0.8, 0.8])
SCOPE = np.array([[1, 1, 1, 1],        # UA
                  [1, 1, 1, 1],        # VE
                  [1, 1, 1, 0],        # UC (commands to PLCs)
                  [0, 0, 0, 1],        # MW (HMI host)
                  [1, 1, 1, 1]], float)  # DoS
VULN = np.array([0.9, 0.6, 0.9, 0.5, 0.7])
P0 = np.array([0.7, 0.6, 0.6, 0.7, 0.5])
STAGE_MAP = np.array([[0, 0, 0, 0, 0],          # normal
                      [0.6, 0.4, 0, 0, 0],      # A
                      [1.0, 0, 0, 0, 0],        # B
                      [0, 0, 0.8, 0.2, 0],      # C
                      [0, 0, 0, 0, 1.0]])       # D
DEFAULTS = dict(p0=0.02, tau_s=1800.0, dt_s=60.0, delta=0.6)


def threat_probabilities(proba, gate, classes, p0=0.02, tau_s=1800.0, dt_s=60.0):
    """proba: (n, n_classes) stage posteriors per window (chronological, spacing dt_s); gate: Tier-1 flags."""
    full = np.zeros((len(proba), 5))
    for j, c in enumerate(classes):
        full[:, int(c)] = proba[:, j]
    q = (full @ STAGE_MAP) * np.asarray(gate, float)[:, None]
    q = np.clip(q, 0, 1)
    gamma = np.exp(-dt_s / tau_s)
    S = np.zeros(len(THREATS))
    p = np.zeros((len(q), len(THREATS)))
    for i in range(len(q)):
        S = gamma * S - np.log(1 - 0.99 * q[i])
        p[i] = 1 - (1 - p0) * np.exp(-S)
    return p


def risk_series(p, delta=0.6):
    """Corrected and original risk, protection and O1 threat-vector component from threat probabilities p (n, 5)."""
    P = P0[None, :] * (1 - delta * p[:, [4]])                       # (n, 5)
    T = p[:, :, None] * CRIT[None, :, None] * SCOPE[None]           # (n, m, r)
    base = T * R_IMPORTANCE[None, None, :] * VULN[None, :, None]
    Z = (CRIT[:, None] * SCOPE * R_IMPORTANCE[None, :] * VULN[:, None]).sum()
    rs_corr = (base * (1 - P)[:, :, None]).sum((1, 2)) / Z
    rs_orig = (base * P[:, :, None]).sum((1, 2)) / Z
    theta = 1 - np.prod(1 - p, axis=1)
    # decomposition of the change of the original form: threat-driven vs protection-driven part
    return dict(rs_corr=rs_corr, rs_orig=rs_orig, P=P, theta=theta)


def protection_effect(p, delta=0.6):
    """Risk with the threat tensor frozen and only the protection changing (isolates the sign of dRS/dP)."""
    P_dyn = P0[None, :] * (1 - delta * p[:, [4]])
    T = p[:, :, None] * CRIT[None, :, None] * SCOPE[None]
    base = T * R_IMPORTANCE[None, None, :] * VULN[None, :, None]
    Z = (CRIT[:, None] * SCOPE * R_IMPORTANCE[None, :] * VULN[:, None]).sum()
    corr_static = (base * (1 - P0)[None, :, None]).sum((1, 2)) / Z
    orig_static = (base * P0[None, :, None]).sum((1, 2)) / Z
    corr_dyn = (base * (1 - P_dyn)[:, :, None]).sum((1, 2)) / Z
    orig_dyn = (base * P_dyn[:, :, None]).sum((1, 2)) / Z
    return dict(corr_protection_part=corr_dyn - corr_static, orig_protection_part=orig_dyn - orig_static)
