"""E1 - Testbed sanity: traffic statistics, visible regime shifts, campaign timeline, vocabulary.
Outputs: results/e1_testbed.json, figures e1_overview_*, e1_campaign_timeline_*, e1_fc_distribution_*.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np

import ics_tokens as IT
import testbed as tb

SEEDS = [0, 1, 2]


def stats(seed):
    ds = tb.get_dataset(seed)
    tx, meta = ds["tx"], ds["meta"]
    sb = tb.split_bounds(meta, "sec")
    out = dict(seed=seed, n_tx=int(len(tx["t"])), n_days=meta["config"]["n_days"])
    splits = {}
    for name, (a, b) in sb.items():
        m = (tx["t"] >= a) & (tx["t"] < b)
        st = tx["stage"][m]
        lab = ds["lab_step"][a // tb.STEP: b // tb.STEP]
        splits[name] = dict(hours=(b - a) / 3600, n_tx=int(m.sum()), tx_per_s=float(m.sum() / (b - a)),
                            malicious_tx=int((st > 0).sum()),
                            malicious_tx_by_stage={tb.STAGES[s]: int((st == s).sum()) for s in range(1, 5)},
                            attack_step_frac=float((lab > 0).mean()),
                            attack_steps_by_stage={tb.STAGES[s]: int((lab == s).sum()) for s in range(1, 5)})
    out["splits"] = splits
    camps = meta["campaigns"]
    out["campaigns"] = dict(
        train=len([c for c in camps if c["split"] == "train"]), test=len([c for c in camps if c["split"] == "test"]),
        stages_present={sp: {tb.STAGES[s]: sum(1 for c in camps if c["split"] == sp and any(x[0] == s for x in c["stages"]))
                             for s in range(1, 5)} for sp in ("train", "test")},
        spoofed={sp: sum(1 for c in camps if c["split"] == sp and c["spoof"]) for sp in ("train", "test")},
        stealth={sp: [round(c["stealth"], 3) for c in camps if c["split"] == sp] for sp in ("train", "test")},
        c_kinds={sp: dict(Counter(c["c_kind"] for c in camps if c["split"] == sp and any(x[0] == 3 for x in c["stages"])))
                 for sp in ("train", "test")},
        d_kinds={sp: dict(Counter(c["d_kind"] for c in camps if c["split"] == sp and any(x[0] == 4 for x in c["stages"])))
                 for sp in ("train", "test")},
        stage_minutes={tb.STAGES[s]: [round((x[2] - x[1]) / 60, 1) for c in camps for x in c["stages"] if x[0] == s]
                       for s in range(1, 5)},
        list=[dict(cid=c["cid"], split=c["split"], stealth=round(c["stealth"], 3), spoof=c["spoof"],
                   c_kind=c["c_kind"], d_kind=c["d_kind"],
                   stages=[(tb.STAGES[s], round(a / 3600, 3), round((b - a) / 60, 1)) for s, a, b in c["stages"]])
              for c in camps])
    reg = meta["regimes"]
    out["regimes"] = dict(r1_onsets_h=[round(t / 3600, 2) for t in reg["r1"]],
                          r2_windows_h=[(round(s / 3600, 2), round((e - s) / 60, 1)) for s, e in reg["r2"]],
                          r3_onset_h=round(reg["r3"] / 3600, 2) if reg["r3"] else None)
    # function codes / exceptions / sources: benign vs malicious
    ben, mal = tx["stage"] == 0, tx["stage"] > 0
    out["fc_benign"] = {int(k): int(v) for k, v in Counter(tx["fc"][ben & (tx["dir"] == 0)].tolist()).items()}
    out["fc_malicious"] = {int(k): int(v) for k, v in Counter(tx["fc"][mal & (tx["dir"] == 0)].tolist()).items()}
    out["exc_benign"] = {int(k): int(v) for k, v in Counter(tx["exc"][ben].tolist()).items()}
    out["exc_malicious"] = {int(k): int(v) for k, v in Counter(tx["exc"][mal].tolist()).items()}
    out["src_benign"] = {tb.SRC_ROLES[k]: int(v) for k, v in Counter(tx["src"][ben].tolist()).items()}
    out["src_malicious"] = {tb.SRC_ROLES[k]: int(v) for k, v in Counter(tx["src"][mal].tolist()).items()}
    # vocabulary
    tokz = IT.Tokenizer().fit(tx, (tx["t"] < sb["train"][1]) & ben)
    tok = tokz.transform(tx)
    seen_train = np.bincount(tok[tx["t"] < sb["train"][1]].ravel().astype(int), minlength=IT.V) > 0
    seen_all = np.bincount(tok.ravel().astype(int), minlength=IT.V) > 0
    seen_benign = np.bincount(tok[ben].ravel().astype(int), minlength=IT.V) > 0
    seen_mal = np.bincount(tok[mal].ravel().astype(int), minlength=IT.V) > 0
    out["vocab"] = dict(V=IT.V, fields={f: len(IT.FIELD_TOKENS[f]) for f in IT.FIELDS}, observed=int(seen_all.sum()),
                        observed_train_normal=int(seen_train.sum()),
                        only_in_malicious=[IT.VOCAB[i] for i in range(IT.V) if seen_mal[i] and not seen_benign[i]],
                        benign_test_not_in_train=[IT.VOCAB[i] for i in range(IT.V)
                                                  if not seen_train[i] and np.any(tok[ben & (tx["t"] >= sb["test"][0])] == i)])
    return out, ds


def figures(ds):
    import matplotlib.pyplot as plt
    import plotting as PL
    meta, tx, tel = ds["meta"], ds["tx"], ds["tel"]
    reg = meta["regimes"]
    # overview: first test day (R1 x2, R2, R3)
    a = int(meta["config"]["atk_end"])
    b = a + tb.DAY
    step = 60
    t = np.arange(a, b, step)
    th = t / 3600.0
    m = (tx["t"] >= a) & (tx["t"] < b) & (tx["dir"] == 0)
    req = np.bincount(((tx["t"][m] - a) // tb.STEP).astype(int), minlength=tb.DAY // tb.STEP)
    exc = np.bincount(((tx["t"][(tx["t"] >= a) & (tx["t"] < b) & (tx["exc"] != 0)] - a) // tb.STEP).astype(int),
                      minlength=tb.DAY // tb.STEP)
    lab = ds["lab_step"][a // tb.STEP: b // tb.STEP]
    ths = (a + np.arange(tb.DAY // tb.STEP) * tb.STEP) / 3600

    def mk(lang):
        fig, axs = plt.subplots(4, 1, figsize=(7.2, 6.0), sharex=True)
        axs[0].plot(th, tel["level"][a:b:step], lw=0.6, color="#1f77b4")
        axs[0].set_ylabel(PL.L(lang, "level"))
        axs[1].plot(th, tel["chlorine"][a:b:step], lw=0.6, color="#2ca02c")
        axs[1].set_ylabel(PL.L(lang, "chlorine"))
        axs[2].plot(ths, req, lw=0.4, color="0.3")
        axs[2].set_ylabel(PL.L(lang, "req_rate"))
        axs[3].plot(ths, exc, lw=0.5, color="#d62728")
        axs[3].set_ylabel(PL.L(lang, "exc_rate"))
        axs[3].set_xlabel(PL.L(lang, "time_h"))
        for ax in axs:
            PL.shade_stages(ax, ths, lab, alpha=0.2, lang=lang, legend=(ax is axs[0]))
            for tt in reg["r1"]:
                if a <= tt < b:
                    ax.axvline(tt / 3600, color="k", ls=":", lw=0.8)
            for s, e in reg["r2"]:
                if a <= s < b:
                    ax.axvspan(s / 3600, e / 3600, color="0.5", alpha=0.15, lw=0)
            if reg["r3"] and a <= reg["r3"] < b:
                ax.axvline(reg["r3"] / 3600, color="k", ls="-.", lw=0.9)
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        h, l_ = axs[0].get_legend_handles_labels()
        h += [Line2D([], [], color="k", ls=":", lw=0.8), Patch(color="0.5", alpha=0.3), Line2D([], [], color="k", ls="-.")]
        l_ += [PL.L(lang, "r1"), PL.L(lang, "r2"), PL.L(lang, "r3")]
        axs[0].legend(h, l_, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.45), frameon=False)
        fig.tight_layout()
        return fig

    PL.save_both(mk, "e1_overview")

    # campaign timeline: first test campaign with >= 3 stages
    camp = [c for c in meta["campaigns"] if c["split"] == "test" and len(c["stages"]) >= 3][0]
    ca = int(min(s[1] for s in camp["stages"]) - 1200)
    cb = int(max(s[2] for s in camp["stages"]) + 1800)
    n10 = (cb - ca) // tb.STEP
    mm = (tx["t"] >= ca) & (tx["t"] < cb) & (tx["dir"] == 0)
    idx = ((tx["t"][mm] - ca) // tb.STEP).astype(int)
    ben = np.bincount(idx[tx["stage"][mm] == 0], minlength=n10 + 1)[:n10]
    mal = np.bincount(idx[tx["stage"][mm] > 0], minlength=n10 + 1)[:n10]
    tt = (ca + np.arange(n10) * tb.STEP) / 60.0 - ca / 60.0
    lab_c = ds["lab_step"][ca // tb.STEP: ca // tb.STEP + n10]
    sel_tel = "chlorine" if camp["c_kind"] == "chlor_ramp" else ("pressure" if camp["c_kind"] == "valve_ramp" else "level")

    def mk2(lang):
        fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True)
        axs[0].plot(tt, ben, lw=0.5, color="0.4", label=PL.L(lang, "normal"))
        axs[0].set_ylabel("Benign\nreq. / 10 s" if lang == "en" else "Легітимні\nзапити / 10 с")
        axs[1].plot(tt, mal, lw=0.6, color="#d62728", label=PL.L(lang, "attack"))
        axs[1].set_ylabel("Malicious\nreq. / 10 s" if lang == "en" else "Зловмисні\nзапити / 10 с")
        x = ca + np.arange(n10) * tb.STEP
        axs[2].plot((x - ca) / 60.0, tel[sel_tel][x], lw=0.7, color="#1f77b4")
        axs[2].set_ylabel(PL.L(lang, sel_tel))
        axs[2].set_xlabel(PL.L(lang, "time_min"))
        for ax in axs:
            PL.shade_stages(ax, tt, lab_c, alpha=0.25, lang=lang, legend=(ax is axs[0]))
        axs[0].legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.35), frameon=False)
        fig.tight_layout()
        return fig

    PL.save_both(mk2, "e1_campaign_timeline")
    return camp


def fc_figure(st):
    import matplotlib.pyplot as plt
    import plotting as PL
    fcs = sorted(set(st["fc_benign"]) | set(st["fc_malicious"]))
    nb = np.array([st["fc_benign"].get(f, 0) for f in fcs], float)
    nm = np.array([st["fc_malicious"].get(f, 0) for f in fcs], float)

    def mk(lang):
        fig, ax = plt.subplots(figsize=(5.0, 2.6))
        x = np.arange(len(fcs))
        ax.bar(x - 0.2, nb / nb.sum(), 0.4, color="0.5", label=PL.L(lang, "normal"))
        ax.bar(x + 0.2, nm / nm.sum(), 0.4, color="#d62728", label=PL.L(lang, "attack"))
        ax.set_yscale("log")
        ax.yaxis._keep_fmt = True
        ax.set_xticks(x)
        ax.set_xticklabels([str(f) for f in fcs])
        ax.set_xlabel(PL.L(lang, "fc"))
        ax.set_ylabel(PL.L(lang, "fraction"))
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    PL.save_both(mk, "e1_fc_distribution")


def main():
    res = {}
    for s in SEEDS:
        st, ds = stats(s)
        res[s] = st
        C.log(f"seed {s}: {st['n_tx']} tx, test attack frac {st['splits']['test']['attack_step_frac']:.3f}")
        if s == 0:
            camp = figures(ds)
            fc_figure(st)
            res["timeline_campaign"] = camp["cid"]
    res["note"] = "SYNTHETIC testbed (src/testbed.py); see results/testbed.md"
    C.save_json(res, C.RESULTS / "e1_testbed.json")
    C.log("E1 done")


if __name__ == "__main__":
    main()
