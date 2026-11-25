from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.tv_model import TVParams, build_net, run_model
from viz.net_drawer import draw_net

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BASE_LAYOUT = {
    "P1": (0.3, 3.2),
    "T1": (1.9, 3.2),
    "P2": (3.8, 3.2),
    "T2": (5.7, 3.2),
    "P3": (5.7, 5.0),
    "P4": (7.6, 3.2),
    "T3": (9.5, 3.2),
    "P5": (11.2, 3.2),
    "T4": (8.9, 1.25),
    "P6": (7.6, 0.0),
    "T5": (5.7, 0.0),
    "P7": (5.7, -1.8),
}
BASE_MODE = {"T2": "split", "T4": "right", "T5": "splitdown"}
BASE_CURVED = {
    ("P1", "T1"): 0.35,
    ("T1", "P1"): 0.35,
    ("P3", "T2"): -0.3,
    ("T2", "P3"): -0.3,
    ("P7", "T5"): 0.3,
    ("T5", "P7"): 0.3,
}
BASE_LABELS = {
    "P1": "left",
    "P3": "right",
    "P7": "right",
    "P6": "bottom",
    "P5": "top",
}

MOD2_LAYOUT = dict(BASE_LAYOUT)
MOD2_LAYOUT.update(
    {"P8": (3.8, 0.0), "T7": (2.9, 1.6), "T6": (2.0, 0.0), "P9": (0.3, 0.0)}
)
MOD2_LABELS = dict(BASE_LABELS, P8="bottom", P9="bottom")
MOD2_MODE = dict(BASE_MODE, T7="left", T6="below", T5="above")

MOD3_LAYOUT = {
    "P1": (0.3, 3.2),
    "T1": (1.7, 3.2),
    "P10": (3.2, 3.2),
    "T8": (4.6, 3.2),
    "P11": (4.6, 5.0),
    "P2": (6.2, 3.2),
    "T2": (7.9, 3.2),
    "P3": (7.9, 5.0),
    "P4": (9.6, 3.2),
    "T3": (11.3, 3.2),
    "P5": (12.9, 3.2),
    "T4": (10.9, 1.25),
    "P6": (9.6, 0.0),
    "T5": (7.9, 0.0),
    "P7": (7.9, -1.8),
}
MOD3_MODE = {"T2": "split", "T4": "right", "T5": "splitdown", "T8": "below"}
MOD3_CURVED = {**BASE_CURVED, ("P11", "T8"): -0.3, ("T8", "P11"): -0.3}
MOD3_LABELS = dict(BASE_LABELS, P11="right")


def formal_figures():
    nets = {
        "base": (
            TVParams(),
            BASE_LAYOUT,
            BASE_CURVED,
            BASE_LABELS,
            (12, 6.4),
            BASE_MODE,
        ),
        "mod1": (
            TVParams(batch=2),
            BASE_LAYOUT,
            BASE_CURVED,
            BASE_LABELS,
            (12, 6.4),
            BASE_MODE,
        ),
        "mod2": (
            TVParams(p_direct=0.4),
            MOD2_LAYOUT,
            BASE_CURVED,
            MOD2_LABELS,
            (12, 6.4),
            MOD2_MODE,
        ),
        "mod3": (
            TVParams(extra_stage=True),
            MOD3_LAYOUT,
            MOD3_CURVED,
            MOD3_LABELS,
            (13.5, 6.4),
            MOD3_MODE,
        ),
    }
    for name, (prm, lay, cur, lab, fs, mode) in nets.items():
        net = build_net(prm)
        net.reset()
        draw_net(
            net,
            lay,
            style="formal",
            curved=cur,
            label_pos=lab,
            figsize=fs,
            font=12,
            tlabel_mode=mode,
            fname=os.path.join(FIG, f"spn_{name}.png"),
            arc_label_shift={("T1", "P2"): (0.0, 0.22)},
        )


EDITOR_LAYOUT = {
    "P1": (0.0, 3.4),
    "T1": (2.2, 3.4),
    "P2": (4.6, 3.4),
    "T2": (7.0, 3.4),
    "P3": (7.0, 5.4),
    "P4": (9.4, 3.4),
    "T3": (11.8, 3.4),
    "P5": (14.2, 3.4),
    "T4": (11.0, 1.3),
    "P6": (9.4, 0.0),
    "T5": (7.0, 0.0),
    "P7": (7.0, -2.0),
}
EDITOR_MOD3_LAYOUT = {
    "P1": (0.0, 3.4),
    "T1": (2.0, 3.4),
    "P10": (4.0, 3.4),
    "T8": (6.0, 3.4),
    "P11": (6.0, 5.4),
    "P2": (8.2, 3.4),
    "T2": (10.4, 3.4),
    "P3": (10.4, 5.4),
    "P4": (12.6, 3.4),
    "T3": (14.8, 3.4),
    "P5": (17.0, 3.4),
    "T4": (14.0, 1.3),
    "P6": (12.6, 0.0),
    "T5": (10.4, 0.0),
    "P7": (10.4, -2.0),
}
EDITOR_MOD3_LAYOUT = {k: (v[0] * 1.15, v[1]) for k, v in EDITOR_MOD3_LAYOUT.items()}
EDITOR_MODE = {"T1": "below", "T2": "below", "T3": "below", "T4": "right", "T5": "splitdown"}
EDITOR_MOD2_MODE = dict(EDITOR_MODE, T7="left", T6="below", T5="above")
EDITOR_MOD3_MODE = dict(EDITOR_MODE, T8="below")
EDITOR_MOD2_LAYOUT = dict(EDITOR_LAYOUT)
EDITOR_MOD2_LAYOUT.update({"P8": (4.9, 0.0), "T7": (3.7, 1.35), "T6": (1.9, 0.0), "P9": (-0.3, 0.0)})


def editor_figure(
    prm, layout, t_stop, fname, figsize, seed=3, curved=None, mode=None
):
    _, sim = run_model(prm, t_mod=t_stop, t_warm=0.0, seed=seed)
    net = sim.net
    draw_net(
        net,
        layout,
        style="editor",
        curved=curved or BASE_CURVED,
        place_label="name",
        label_pos={"P7": "bottom", "P9": "top", "P8": "bottom", "P6": "bottom"},
        figsize=figsize,
        font=13,
        fname=os.path.join(FIG, fname),
        tlabel_mode=mode or EDITOR_MODE,
    )
    return {p.short: p.mark for p in net.places}, {
        t.short: t.buffer for t in net.transitions
    }


if __name__ == "__main__":
    formal_figures()
    print(
        editor_figure(
            TVParams(), EDITOR_LAYOUT, 1534.0, "editor_base.png", (13, 6.6), seed=3
        )
    )
    print(
        editor_figure(
            TVParams(p_direct=0.4),
            EDITOR_MOD2_LAYOUT,
            2210.0,
            "editor_mod2.png",
            (13, 6.6),
            seed=4,
            mode=EDITOR_MOD2_MODE,
        )
    )
    print(
        editor_figure(
            TVParams(extra_stage=True),
            EDITOR_MOD3_LAYOUT,
            1830.0,
            "editor_mod3.png",
            (16, 6.6),
            seed=5,
            curved=MOD3_CURVED,
            mode=EDITOR_MOD3_MODE,
        )
    )
