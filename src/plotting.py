"""Plotting helpers: every figure is produced twice, figures/<name>_en.png and figures/<name>_uk.png
(300 dpi, all labels/legends/axes in the language of the version; decimal comma in the UK version)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from d2common import FIGURES

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})

STAGE_COLORS = {1: "#f2c14e", 2: "#7fb3d5", 3: "#e07a5f", 4: "#8e6c8a"}
METHOD_COLORS = {"meta": "#1f77b4", "nometa": "#9467bd", "heuristic": "#2ca02c", "fixed25": "#ff7f0e",
                 "fixed100": "#d62728", "fixed200": "#8c564b", "lstm_ae": "#7f7f7f", "iforest": "#bcbd22",
                 "pca": "#17becf"}

LABELS = {
    "en": {
        "time_h": "Time [h]", "time_min": "Time [min]", "time_s": "Time [s]", "time_d": "Time [days]",
        "window": "Window $\\hat w_t$ [steps]", "score": "Anomaly score", "threshold": "Threshold",
        "stage_1": "A recon", "stage_2": "B collection", "stage_3": "C manipulation", "stage_4": "D impair",
        "meta": "Meta-learned (ours)", "nometa": "No meta-loss", "heuristic": "Heuristic (CUSUM reset)",
        "fixed25": "Fixed W=25", "fixed100": "Fixed W=100", "fixed200": "Fixed W=200",
        "lstm_ae": "LSTM-AE (W=30)", "iforest": "Isolation Forest", "pca": "PCA reconstruction",
        "r1": "R1 day/night", "r2": "R2 maintenance", "r3": "R3 HMI update", "attack": "Attack",
        "level": "Tank level [m]", "chlorine": "Chlorine [mg/L]", "pressure": "Pressure [bar]",
        "req_rate": "Requests per 10 s", "exc_rate": "Exceptions per 10 s", "count": "Count",
        "auroc": "AUROC", "auprc": "AUPRC", "f1": "F1", "fpr": "FPR", "fpr_drift": "FPR (drift ±10 min)",
        "recall": "Recall", "precision": "Precision", "budget": "Bridging budget [% of window transactions]",
        "eps": "Perturbation radius ε (sup-norm of edge-weight change)", "cert_acc": "Certified accuracy",
        "clean_acc": "Clean accuracy", "rank": "CP rank", "chunk": "Calibration chunk",
        "r_star": "R* (topological)", "r_cc": "CORCONDIA rank", "risk": "Risk score",
        "risk_corr": "Corrected RS = R·T·V·(1−P)", "risk_orig": "Original O2 form R·T·V·P",
        "threat_p": "Threat probability $p_m(t)$", "protection": "Protection P(t)",
        "latency": "Latency per window [ms]", "macro_f1": "Stage macro-F1", "fraction": "Fraction",
        "fc": "Function code", "normal": "Normal", "relerr": "Relative error", "penalty": "Penalty",
        "objective": "Objective J(R)", "corcondia": "Core consistency [%]", "birth": "Birth", "death": "Death",
        "landscape": "Landscape value", "scale": "Filtration scale", "tags": "HAI test1",
        "defence_none": "No defence", "defence_rate": "Rate limit", "defence_floor": "Floor W_min",
        "defence_dual": "Dual window", "defence_all": "All defences", "with_a1": "With A1", "without_a1": "Without A1",
        "ua": "Unauthorised access", "ve": "Vuln. exploitation", "uc": "Unauthorised command",
        "mw": "Malware", "dos": "Denial of service", "value": "Value", "variant": "Variant",
        "accuracy": "Accuracy", "tier2_frac": "Fraction of windows sent to Tier 2",
        "stage_macro_f1": "Stage macro-F1", "window_s": "Window $\\hat w_t$ [s]",
    },
    "uk": {
        "time_h": "Час [год]", "time_min": "Час [хв]", "time_s": "Час [с]", "time_d": "Час [доба]",
        "window": "Вікно $\\hat w_t$ [кроки]", "score": "Оцінка аномальності", "threshold": "Поріг",
        "stage_1": "A розвідка", "stage_2": "B збирання", "stage_3": "C маніпуляція", "stage_4": "D порушення",
        "meta": "Метанавчене (наше)", "nometa": "Без мета-втрат", "heuristic": "Евристика (скидання CUSUM)",
        "fixed25": "Фіксоване W=25", "fixed100": "Фіксоване W=100", "fixed200": "Фіксоване W=200",
        "lstm_ae": "LSTM-АК (W=30)", "iforest": "Ізолюючий ліс", "pca": "Реконструкція PCA",
        "r1": "R1 день/ніч", "r2": "R2 обслуговування", "r3": "R3 оновлення HMI", "attack": "Атака",
        "level": "Рівень у резервуарі [м]", "chlorine": "Хлор [мг/л]", "pressure": "Тиск [бар]",
        "req_rate": "Запитів за 10 с", "exc_rate": "Винятків за 10 с", "count": "Кількість",
        "auroc": "AUROC", "auprc": "AUPRC", "f1": "F1", "fpr": "FPR", "fpr_drift": "FPR (дрейф ±10 хв)",
        "recall": "Повнота", "precision": "Точність", "budget": "Бюджет містків [% транзакцій вікна]",
        "eps": "Радіус збурення ε (sup-норма зміни ваг ребер)", "cert_acc": "Сертифікована точність",
        "clean_acc": "Точність без збурень", "rank": "Ранг CP", "chunk": "Блок калібрування",
        "r_star": "R* (топологічний)", "r_cc": "Ранг CORCONDIA", "risk": "Оцінка ризику",
        "risk_corr": "Виправлена RS = R·T·V·(1−P)", "risk_orig": "Початкова форма O2 R·T·V·P",
        "threat_p": "Імовірність загрози $p_m(t)$", "protection": "Захищеність P(t)",
        "latency": "Затримка на вікно [мс]", "macro_f1": "Макро-F1 за стадіями", "fraction": "Частка",
        "fc": "Код функції", "normal": "Норма", "relerr": "Відносна похибка", "penalty": "Штраф",
        "objective": "Цільова функція J(R)", "corcondia": "Узгодженість ядра [%]", "birth": "Народження",
        "death": "Смерть", "landscape": "Значення ландшафту", "scale": "Масштаб фільтрації",
        "tags": "HAI test1", "defence_none": "Без захисту", "defence_rate": "Обмеження швидкості",
        "defence_floor": "Нижня межа W_min", "defence_dual": "Подвійне вікно", "defence_all": "Усі захисти",
        "with_a1": "З атакою A1", "without_a1": "Без атаки A1",
        "ua": "Несанкціонований доступ", "ve": "Експлуатація вразливостей", "uc": "Несанкціонована команда",
        "mw": "Шкідливе ПЗ", "dos": "Відмова в обслуговуванні", "value": "Значення", "variant": "Варіант",
        "accuracy": "Точність (accuracy)", "tier2_frac": "Частка вікон, переданих на рівень 2",
        "stage_macro_f1": "Макро-F1 за стадіями", "window_s": "Вікно $\\hat w_t$ [с]",
    },
}


def L(lang, key):
    return LABELS[lang].get(key, key)


def _comma(x, pos=None):
    s = f"{x:g}"
    return s.replace(".", ",").replace("-", "−")


def localize_axes(fig, lang):
    if lang != "uk":
        return
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "linear" and not getattr(axis, "_keep_fmt", False):
                axis.set_major_formatter(FuncFormatter(_comma))


def save_both(make_fig, name):
    """make_fig(lang) -> matplotlib Figure. Saves figures/<name>_en.png and _uk.png at 300 dpi."""
    paths = []
    for lang in ("en", "uk"):
        fig = make_fig(lang)
        localize_axes(fig, lang)
        p = FIGURES / f"{name}_{lang}.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(p))
    return paths


def shade_stages(ax, t, lab, alpha=0.25, lang="en", legend=True):
    """Shade contiguous stage intervals; t = x-coordinates per sample, lab = stage per sample."""
    import numpy as np
    lab = np.asarray(lab)
    seen = set()
    for s in (1, 2, 3, 4):
        y = (lab == s).astype(int)
        d = np.diff(np.r_[0, y, 0])
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for a, b in zip(st, en):
            kw = {}
            if legend and s not in seen:
                kw["label"] = L(lang, f"stage_{s}")
                seen.add(s)
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=STAGE_COLORS[s], alpha=alpha, lw=0, **kw)
