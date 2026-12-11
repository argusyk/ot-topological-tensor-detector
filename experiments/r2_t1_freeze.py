"""R2 -> freeze: applies the T1 freezing rule (results/ROUNDS_T1.md, section 2.2) to the R1/R2 validation results
and writes the T1 part of results/FROZEN_CONFIG.json (settings + SHA-256 of code and HAI model files).  Other parts
of FROZEN_CONFIG.json (e.g. T2) are kept unchanged.

Rule:  primary Tier-1 window = best fixed window on validation, unless a meta-learned variant (or the risk-coupled
       window T1-e on the fixed base) helps against it by the decision rule of section 0 -> then that variant.
       refined O4 = meta-learned variant with the highest mean validation AUPRC among those that help against both
       O4 meta and the heuristic (combinations only if they help over each of their parts); differences < 0.002
       are resolved in favour of fewer components.
Run:  python experiments/r2_t1_freeze.py [--dry]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C  # noqa: E402

import tier1 as T1
import tier1_meta as TM

META_LEARNED = ["b", "a", "d03", "d3", "d10", "d30", "c", "abd", "ac", "acd", "ad", "cd"]
N_COMP = dict(b=1, a=1, d03=1, d3=1, d10=1, d30=1, c=1, abd=3, ac=2, acd=3, ad=2, cd=2)
CODE = ["src/tier1.py", "src/tier1_meta.py", "src/d2common.py", "experiments/r1_tier1_common.py",
        "experiments/r1_tier1_variants.py", "experiments/r2_tier1_variants.py", "experiments/r2_tier1_threat.py",
        "experiments/r1_hai_common.py", "experiments/r1_hai_variants.py", "experiments/r2_hai_variants.py",
        "experiments/r3_hai_final.py", "experiments/r2_t1_freeze.py", "experiments/r3_tier1_final.py",
        "experiments/r2_tier1_oracle_ext.py", "experiments/e2_tier1.py"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def decide():
    r2 = C.load_json(C.RESULTS / "r2_tier1_variants.json")
    summ, paired, pr2 = r2["summary"], r2["paired"], r2.get("paired_r2", {})
    best_fixed = r2["best_fixed_on_val"]
    auprc = lambda v: summ[v]["atk"]["auprc"]["mean"]
    log = []
    # combinations must help over each of their parts
    combo_ok = {}
    r1 = C.load_json(C.RESULTS / "r1_tier1_variants.json")
    ac_parts = [r1["paired"]["ac"]["vs_c_init"]["helps"]]
    a_c = r1["per_seed"]
    # a + c vs a and vs c (R1 numbers, paired by seed)
    for ref in ("a", "c"):
        d = [a_c["ac"][s]["atk"]["auprc"] - a_c[ref][s]["atk"]["auprc"] for s in a_c["ac"]]
        ac_parts.append(sum(d) / len(d) > 0 and sum(x > 0 for x in d) >= 2)
    combo_ok["ac"] = all(ac_parts)
    combo_ok["abd"] = False          # b does not help on its own (R1); not kept
    for v in ("acd", "ad", "cd"):
        if v in pr2:
            combo_ok[v] = all(c["helps"] for k, c in pr2[v].items() if k.startswith("vs_"))
    cand_primary = [v for v in META_LEARNED if v in paired and paired[v]["vs_best_fixed"]["helps"]
                    and combo_ok.get(v, True)]
    thr_path = C.RESULTS / "r2_tier1_threat.json"
    t1e = None
    if thr_path.exists():
        th = C.load_json(thr_path)
        key = th["chosen_on_val"][th["fixed_base"]]
        t1e = dict(evaluated=True, fixed_base=th["fixed_base"], chosen=th["chosen_on_val"],
                   helps_vs_best_fixed=th["paired"][key]["vs_best_fixed"]["helps"],
                   auprc_val=th["summary"][key]["atk"]["auprc"]["mean"])
        ka = th["chosen_on_val"].get("ac")
        if ka:
            t1e["ac_helps_vs_ac"] = th["paired"][ka]["vs_base"]["helps"]
            t1e["ac_helps_vs_best_fixed"] = th["paired"][ka]["vs_best_fixed"]["helps"]
        if t1e["helps_vs_best_fixed"]:
            cand_primary.append("T1-e:" + key)
    else:
        t1e = dict(evaluated=False, reason="threat files from Tier 2 (results/r2_threat_seed<s>.npz) not available "
                                           "when the T1 configuration was frozen")
    if cand_primary:
        score = lambda v: (t1e["auprc_val"] if v.startswith("T1-e") else auprc(v))
        primary = max(cand_primary, key=score)
    else:
        primary = best_fixed
    log.append(f"primary candidates beating {best_fixed}: {cand_primary or 'none'} -> primary = {primary}")
    cand_ref = [v for v in META_LEARNED if v in paired and paired[v]["vs_meta"]["helps"]
                and paired[v]["vs_heuristic"]["helps"] and combo_ok.get(v, True)]
    if cand_ref:
        top = max(auprc(v) for v in cand_ref)
        near = [v for v in cand_ref if top - auprc(v) < 0.002]
        refined = min(near, key=lambda v: (N_COMP[v], -auprc(v)))
    else:
        refined = "meta"
    log.append(f"refined-O4 candidates (help vs meta and heuristic): "
               f"{[(v, round(auprc(v), 4)) for v in cand_ref]} -> refined O4 = {refined}")
    return dict(best_fixed=best_fixed, primary=primary, refined=refined, combo_ok=combo_ok, t1e=t1e, log=log,
                val=dict({v: dict(auprc=auprc(v), auroc=summ[v]["atk"]["auroc"]["mean"],
                                  fpr=summ[v]["atk"]["fpr"]["mean"], w_std=summ[v]["atk"]["w_std"]["mean"])
                          for v in set([best_fixed, refined, "meta", "heuristic"] +
                                       ([primary] if primary in summ else []))}))


def variant_spec(v):
    import r2_tier1_variants as R2
    if v.startswith("fixed"):
        return dict(rule="fixed", w=float(v[5:]))
    if v in ("meta", "nometa", "heuristic"):
        return dict(rule=v, procedure="E2 (tier1.train_variant, 3 online passes, P=8)")
    s = dict(R2.R1.SPEC[v])
    return dict(rule="policy", **s, procedure="r1_tier1_variants.train_new (episodes if ep, then 3 online passes, P=8)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--mu-star", type=float, default=None)
    ap.add_argument("--hai-addendum", action="store_true",
                    help="after the freeze: record the hashes of the HAI H3/H4 models (trained with the frozen code) "
                         "under the top-level key T1_hai_models; refused once test2 results exist")
    a = ap.parse_args()
    if a.hai_addendum:
        fp = C.RESULTS / "FROZEN_CONFIG.json"
        cur = C.load_json(fp)
        if "T1" not in cur or (C.RESULTS / "r3_hai_final.json").exists():
            raise SystemExit("addendum only between the T1 freeze and the test2 evaluation")
        files = []
        for pat in ("r2hai_h3_pol.pt", "r2hai_h3.json", "r2hai_h4_s*_enc.pt", "r2hai_h4_s*_pol.pt",
                    "r2hai_h4_s*_info.json"):
            files += sorted(C.CACHE.glob(pat))
        code = {p: sha256(C.ROOT / p) for p in CODE if (C.ROOT / p).exists()}
        changed = [p for p, h in code.items() if cur["T1"]["code_hashes"].get(p) != h]
        if changed:
            raise SystemExit(f"code changed since the freeze: {changed}")
        cur["T1_hai_models"] = dict(written_at=datetime.now().isoformat(timespec="seconds"),
                                    note="H3/H4 models trained with the frozen code after the T1 freeze, before any "
                                         "access to test2",
                                    hashes={str(p.relative_to(C.ROOT)).replace("\\", "/"): sha256(p) for p in files})
        tmp = fp.with_name(fp.name + f".tmp{os.getpid()}")
        C.save_json(cur, tmp)
        os.replace(tmp, fp)
        C.log(f"T1_hai_models addendum written ({len(files)} files)")
        return
    d = decide()
    for line in d["log"]:
        C.log(line)
    hai_models = []
    for pat in ("r1hai_h1_s*_enc.pt", "r1hai_h1_s*_pol.pt", "r1hai_h1_s*_info.json", "r2hai_h3_pol.pt",
                "r2hai_h3.json", "r2hai_h4_s*_enc.pt", "r2hai_h4_s*_pol.pt", "r2hai_h4_s*_info.json"):
        hai_models += sorted(C.CACHE.glob(pat))
    t1 = dict(
        frozen_at=datetime.now().isoformat(timespec="seconds"),
        selection="validation only: Tier-1 validation split (thresholds, 99th pct) + attack-train day (metrics) of "
                  "seeds 0-2; rule of results/ROUNDS_T1.md sections 0 and 2.2",
        primary_tier1=dict(variant=d["primary"], spec=(variant_spec(d["primary"]) if not d["primary"].startswith("T1-e")
                                                       else d["t1e"])),
        refined_o4=dict(variant=d["refined"], spec=variant_spec(d["refined"]), mu_star=a.mu_star),
        best_fixed_on_val=d["best_fixed"],
        evaluate_on_seeds_3_7=sorted(set([d["primary"], d["refined"], d["best_fixed"], "heuristic", "meta", "nometa",
                                          "fixed25", "fixed100", "fixed200", "fixed10"])),
        extra_final_variants=["fixed10"],
        final_command="python experiments/r3_tier1_final.py --seed <s> --go   (s = 3..7; then --aggregate)",
        final_outputs=dict(original="results/cache/t1_s<s>.npz (E2 procedure)",
                           refined_primary="results/cache/t1r_s<s>.npz (z_ref, w_ref)",
                           refined_o4="results/cache/t1r_o4_s<s>.npz (z_ref, w_ref)"),
        t1e_risk_coupled=d["t1e"],
        combinations_kept=d["combo_ok"],
        validation_numbers=d["val"],
        tier1_cfg=dict(T1.DEFAULT_CFG), r_cfg=dict(TM.R_CFG),
        scoring="score on the whole stream with P=16 lanes; calibrator (per-feature scale, log, median/MAD) fitted on "
                "the validation split; threshold = its 99th percentile",
        hai=dict(variants=["pca_plain (E8)", "h2_pca_softwin_W1800", "h3_pca_softwin_refined_o4", "e8_gru_meta",
                           "h1_gru_meta_top3", "h4_gru_refined_o4"],
                 final_script="experiments/r3_hai_final.py --hai-test2-dir <dir>",
                 test2_label_alignment="row position"),
        code_hashes={p: sha256(C.ROOT / p) for p in CODE if (C.ROOT / p).exists()},
        hai_model_hashes={str(p.relative_to(C.ROOT)).replace("\\", "/"): sha256(p) for p in hai_models},
    )
    print(json.dumps({k: t1[k] for k in ("primary_tier1", "refined_o4", "evaluate_on_seeds_3_7",
                                          "t1e_risk_coupled")}, indent=1, ensure_ascii=False))
    if a.dry:
        C.save_json(t1, C.CACHE / "t1_frozen_provisional.json")   # for r3_tier1_final.py --dev-check only
        return
    fp = C.RESULTS / "FROZEN_CONFIG.json"
    cur = C.load_json(fp) if fp.exists() else {}
    if "T1" in cur:
        raise SystemExit("FROZEN_CONFIG.json already has a T1 part; refusing to overwrite a freeze")
    cur["T1"] = t1
    tmp = fp.with_name(fp.name + f".tmp{os.getpid()}")
    C.save_json(cur, tmp)
    os.replace(tmp, fp)
    C.log(f"T1 part written to {fp.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
