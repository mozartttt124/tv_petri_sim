from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "font.size": 12,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "savefig.dpi": 220,
    }
)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def transient():
    c = np.load(f"{RES}/transient_curves.npy")
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    labels = [
        "Середній час перебування, хв",
        "Завантаження контролерів",
        "Завантаження настроювача",
    ]
    for k, ax in enumerate(axes):
        for i in range(c.shape[0]):
            ax.plot(
                c[i, :, 0] / 1000,
                c[i, :, k + 1],
                color=C[i],
                lw=1.3,
                label=f"Прогін {i + 1}",
            )
        ax.set_ylabel(labels[k])
        ax.axvline(100, color=MUTED, lw=1, ls="--")
    axes[1].set_ylim(0.93, 0.98)
    axes[2].set_ylim(0.88, 1.0)
    axes[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    axes[-1].set_xlabel("Модельний час t, тис. хв")
    save(fig, "transient.png")


def welch():
    e = np.load(f"{RES}/welch_empty.npy")
    s = np.load(f"{RES}/welch_steady.npy")
    t = (np.arange(len(e)) + 1) * 500 / 1000
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, k, title in (
        (axes[0], 1, "Черга на налаштування (P6)"),
        (axes[1], 0, "Черга на контроль (P2)"),
    ):
        ax.plot(t, e[:, k], color=C[0], label="Початковий стан: черги порожні")
        ax.plot(
            t, s[:, k], color=C[1], label="Початковий стан, близький до сталого"
        )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Модельний час t, тис. хв")
        ax.set_ylabel("Середня довжина черги, телевізорів")
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="lower right", fontsize=11)
    save(fig, "welch.png")


def distribution():
    d = json.load(open(f"{RES}/distribution.json"))
    w, nadj = np.load(f"{RES}/dist_sample.npy")
    a, b = w[nadj == 0], w[nadj > 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    bins = np.arange(6, 48, 2)
    ax.hist(
        a,
        bins=bins,
        density=True,
        color=C[0],
        alpha=0.85,
        edgecolor="white",
        lw=0.8,
        label="Гістограма частот",
    )
    xs = np.linspace(6, 48, 300)
    ax.plot(
        xs,
        stats.gamma.pdf(xs, 2, loc=d["A"]["loc"], scale=d["A"]["theta"]),
        color=INK,
        lw=1.8,
        label="Зсунутий закон Ерланга 2-го порядку",
    )
    ax.set_xlabel("Час перебування, хв")
    ax.set_ylabel("Щільність, 1/хв")
    ax.set_title("а) без повернень на налаштування", fontsize=12)
    ax.legend(fontsize=11)
    ax = axes[1]
    bins = np.linspace(0, 3000, 31)
    bw = bins[1] - bins[0]
    ax.hist(
        b[b < 3000],
        bins=bins,
        weights=np.full((b < 3000).sum(), 1 / (len(b) * bw)),
        color=C[1],
        alpha=0.85,
        edgecolor="white",
        lw=0.8,
        label="Гістограма частот",
    )
    xs = np.linspace(d["B"]["loc"], 3000, 300)
    ax.plot(
        xs,
        stats.expon.pdf(xs, loc=d["B"]["loc"], scale=d["B"]["theta"]),
        color=INK,
        lw=1.8,
        label="Зсунутий експоненціальний закон",
    )
    ax.set_xlabel("Час перебування, хв")
    ax.set_ylabel("Щільність, 1/хв")
    ax.set_title("б) з поверненнями на налаштування", fontsize=12)
    ax.legend(fontsize=11)
    save(fig, "hist_components.png")

    from distribution import Mixture

    mix = Mixture(
        d["mixture"]["pi"],
        d["A"]["loc"],
        d["A"]["theta"],
        d["B"]["loc"],
        d["B"]["theta"],
    )
    fig, ax = plt.subplots(figsize=(9, 4.4))
    xs = np.sort(w)
    ax.step(
        xs,
        np.arange(1, len(xs) + 1) / len(xs),
        where="post",
        color=C[0],
        lw=1.6,
        label="Емпірична функція розподілу",
    )
    grid = np.logspace(np.log10(5), np.log10(5000), 400)
    ax.plot(
        grid,
        mix.cdf(grid),
        color=C[1],
        lw=1.6,
        ls="--",
        label="Суміш законів (теоретична)",
    )
    lam = 1 / (w.mean() - w.min())
    ax.plot(
        grid,
        stats.expon.cdf(grid, loc=w.min(), scale=w.mean() - w.min()),
        color=MUTED,
        lw=1.2,
        ls=":",
        label="Експоненціальний закон з тим самим середнім",
    )
    ax.set_xscale("log")
    ax.set_xlabel(
        "Час перебування телевізора на заключному етапі, хв (логарифмічна шкала)"
    )
    ax.set_ylabel("Ймовірність F(x)")
    ax.legend(loc="lower right", fontsize=11)
    save(fig, "ecdf.png")


def mod1_dynamics():
    d = np.load(f"{RES}/mod1_dynamics.npy")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i in range(d.shape[0]):
        axes[0].plot(
            d[i, :, 0] / 1000,
            d[i, :, 1],
            color=C[i],
            lw=1.3,
            label=f"Прогін {i + 1}",
        )
        axes[1].plot(
            d[i, :, 0] / 1000,
            d[i, :, 2],
            color=C[i],
            lw=1.3,
            label=f"Прогін {i + 1}",
        )
    axes[0].set_title("Черга на контроль (P2)", fontsize=12)
    axes[1].set_title("Черга на налаштування (P6)", fontsize=12)
    for ax in axes:
        ax.set_xlabel("Модельний час t, тис. хв")
        ax.set_ylabel("Довжина черги, телевізорів")
    axes[0].legend(fontsize=11)
    save(fig, "mod1_dynamics.png")


def variants():
    LONG = lambda k: json.load(open(f"{RES}/long_{k}.json"))["summary"]
    names, means, cis = [], [], []
    for key, label in (("base", "Базова модель"), ("mod2", "Модифікація 2"),
                       ("mod3", "Модифікація 3"), ("mod23", "Модифікації 2 і 3"),
                       ("p_ctrl", "+1 контролер"), ("p_adj", "+1 настроювач"),
                       ("p_adj_mod2", "+1 настроювач, мод. 2"),
                       ("p_adj_ctrl", "+1 настроювач, +1 контролер")):
        sw = LONG(key)["W_mean"]
        names.append(label)
        means.append(sw["mean"])
        cis.append(sw["ci95"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(names))[::-1]
    ax.barh(
        y,
        means,
        xerr=cis,
        color=C[0],
        height=0.6,
        error_kw={"ecolor": INK, "lw": 1, "capsize": 3},
    )
    for yi, v, h in zip(y, means, cis):
        ax.text(v + h + 2, yi, f"{v:.1f}", va="center", fontsize=11, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Середній час перебування телевізора на заключному етапі, хв")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(means) * 1.15)
    save(fig, "variants_W.png")

    labels, uc, ua, ue = [], [], [], []
    for key, label in (
        ("base", "Базова"),
        ("mod2", "Мод. 2"),
        ("mod3", "Мод. 3"),
        ("mod23", "Мод. 2 і 3"),
    ):
        s = json.load(open(f"{RES}/long_{key}.json"))["summary"]
        labels.append(label)
        uc.append(s["U_ctrl"]["mean"])
        ua.append(s["U_adj"]["mean"])
        ue.append(s.get("U_extra", {}).get("mean", 0.0))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.3))
    wdt = 0.26
    ax.bar(
        x - wdt, uc, wdt - 0.03, color=C[0], label="Контролери (заключна перевірка)"
    )
    ax.bar(x, ua, wdt - 0.03, color=C[1], label="Настроювач")
    ax.bar(x + wdt, ue, wdt - 0.03, color=C[2], label="Контролер додаткового етапу")
    for xi, v in zip(x, uc):
        ax.text(xi - wdt, v + 0.015, f"{v:.2f}", ha="center", fontsize=11)
    for xi, v in zip(x, ua):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=11)
    for xi, v in zip(x, ue):
        if v > 0:
            ax.text(xi + wdt, v + 0.015, f"{v:.2f}", ha="center", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Коефіцієнт завантаження")
    ax.legend(ncol=3, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="x", visible=False)
    save(fig, "variants_U.png")


def mod1_search():
    m = json.load(open(f"{RES}/modifications.json"))["mod1_search"]
    st = [r for r in m if r["stable"]]
    labels = [f"m={r['m']}, k={r['k']}" for r in st]
    means = [r["stats"]["W_mean"]["mean"] for r in st]
    cis = [r["stats"]["W_mean"]["ci95"] for r in st]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(labels))
    ax.bar(
        x,
        means,
        yerr=cis,
        color=C[0],
        width=0.6,
        error_kw={"ecolor": INK, "lw": 1, "capsize": 3},
    )
    for xi, v, h in zip(x, means, cis):
        ax.text(
            xi,
            v + h + max(means) * 0.02,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Кількість контролерів m та настроювачів k")
    ax.set_ylabel("Середній час перебування, хв")
    ax.set_ylim(0, max(means) * 1.2)
    ax.grid(axis="x", visible=False)
    save(fig, "mod1_search.png")


def regression():
    r = json.load(open(f"{RES}/regression.json"))
    x = np.array([d["x"] for d in r["levels"]])
    u = np.array([d["U_ctrl"]["mean"] for d in r["levels"]])
    w = np.array([d["W_mean"]["mean"] for d in r["levels"]])
    wci = np.array([d["W_mean"]["ci95"] for d in r["levels"]])
    xs = np.linspace(5.6, 8.1, 300)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    b = r["U_model"]["b"]
    axes[0].plot(
        xs, b[0] + b[1] / xs, color=C[1], lw=1.6, label="Рівняння регресії"
    )
    axes[0].plot(x, u, "o", color=C[0], ms=7, label="Результати експериментів")
    axes[0].set_xlabel("Середній інтервал між надходженнями, хв")
    axes[0].set_ylabel("Завантаження контролерів")
    axes[0].legend(fontsize=11)
    b = r["W_model"]["b"]
    xs2 = np.linspace(5.6, 8.1, 300)
    axes[1].plot(
        xs2,
        b[0] + b[1] / (xs2 - r["x_cr"]),
        color=C[1],
        lw=1.6,
        label="Рівняння регресії",
    )
    axes[1].errorbar(
        x,
        w,
        yerr=wci,
        fmt="o",
        color=C[0],
        ms=7,
        ecolor=INK,
        capsize=3,
        label="Результати експериментів",
    )
    axes[1].set_xlabel("Середній інтервал між надходженнями, хв")
    axes[1].set_ylabel("Середній час перебування, хв")
    axes[1].set_ylim(0, 80)
    axes[1].legend(fontsize=11)
    save(fig, "regression.png")


if __name__ == "__main__":
    transient()
    welch()
    distribution()
    mod1_dynamics()
    variants()
    mod1_search()
    regression()
    print("ok")
