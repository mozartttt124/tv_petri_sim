from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

R_PLACE = 0.32
TW, TH = 0.13, 0.95


def _edge_point(center, other, kind):
    cx, cy = center
    ox, oy = other
    dx, dy = ox - cx, oy - cy
    d = math.hypot(dx, dy) or 1.0
    if kind == "place":
        return cx + R_PLACE * dx / d, cy + R_PLACE * dy / d
    hw, hh = TW / 2 + 0.02, TH / 2 + 0.02
    tx = hw / abs(dx) if dx else math.inf
    ty = hh / abs(dy) if dy else math.inf
    t = min(tx, ty)
    return cx + dx * t, cy + dy * t


def draw_net(
    net,
    layout: Dict[str, Tuple[float, float]],
    style: str = "formal",
    curved: Optional[Dict[Tuple[str, str], float]] = None,
    label_pos: Optional[Dict[str, str]] = None,
    place_label: str = "short",
    figsize=(12, 6),
    fname: Optional[str] = None,
    font: float = 10.0,
    show_zero: Optional[bool] = None,
    title: Optional[str] = None,
    arc_label_shift: Optional[Dict[Tuple[str, str], Tuple[float, float]]] = None,
    tlabel_offset: Optional[Dict[str, Tuple[float, float]]] = None,
    tlabel_mode: Optional[Dict[str, str]] = None,
):
    curved = curved or {}
    label_pos = label_pos or {}
    arc_label_shift = arc_label_shift or {}
    tlabel_offset = tlabel_offset or {}
    tlabel_mode = tlabel_mode or {}
    if show_zero is None:
        show_zero = style == "editor"
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")
    ax.axis("off")
    family = "DejaVu Sans" if style == "editor" else "Liberation Serif"

    pos = dict(layout)
    places = {p.short: p for p in net.places}
    trans = {t.short: t for t in net.transitions}

    for t in net.transitions:
        for arcs, incoming in ((t.ins, True), (t.outs, False)):
            for a in arcs:
                ps = a.place.short
                if ps not in pos or t.short not in pos:
                    continue
                src, dst = (ps, t.short) if incoming else (t.short, ps)
                skind = "place" if incoming else "trans"
                dkind = "trans" if incoming else "place"
                rad = curved.get((src, dst), 0.0)
                p0 = _edge_point(pos[src], pos[dst], skind)
                p1 = _edge_point(pos[dst], pos[src], dkind)
                if rad:
                    p0 = _edge_point(pos[src], _rot(pos[src], pos[dst], rad), skind)
                    p1 = _edge_point(
                        pos[dst], _rot(pos[dst], pos[src], -rad), dkind
                    )
                arr = FancyArrowPatch(
                    p0,
                    p1,
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle="-|>",
                    mutation_scale=11 if style == "formal" else 10,
                    lw=1.0 if style == "formal" else 0.9,
                    color="black",
                    linestyle="--" if a.inhibitor else "-",
                    zorder=1,
                )
                ax.add_patch(arr)
                if a.k > 1:
                    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
                    sx, sy = arc_label_shift.get((src, dst), (0.0, 0.18))
                    ax.text(
                        mx + sx,
                        my + sy,
                        str(a.k),
                        fontsize=font,
                        ha="center",
                        va="center",
                        family=family,
                        zorder=5,
                    )

    for code, p in places.items():
        if code not in pos:
            continue
        x, y = pos[code]
        ax.add_patch(
            Circle((x, y), R_PLACE, fc="white", ec="black", lw=1.2, zorder=3)
        )
        m = p.mark
        if m > 0 or show_zero:
            ax.text(
                x,
                y,
                str(m),
                ha="center",
                va="center",
                fontsize=font,
                family=family,
                zorder=4,
            )
        name = code if place_label == "short" else p.name
        if place_label == "both":
            name = f"{code}"
        where = label_pos.get(code, "top")
        off = {
            "top": (0, R_PLACE + 0.16, "center", "bottom"),
            "bottom": (0, -R_PLACE - 0.16, "center", "top"),
            "left": (-R_PLACE - 0.12, 0, "right", "center"),
            "right": (R_PLACE + 0.12, 0, "left", "center"),
        }[where]
        st = "italic" if style == "formal" else "normal"
        ax.text(
            x + off[0],
            y + off[1],
            name,
            ha=off[2],
            va=off[3],
            fontsize=font,
            family=family,
            style=st,
            zorder=4,
        )

    for code, t in trans.items():
        if code not in pos:
            continue
        x, y = pos[code]
        if style == "formal":
            ax.add_patch(
                Rectangle(
                    (x - TW / 2, y - TH / 2),
                    TW,
                    TH,
                    fc="white",
                    ec="black",
                    lw=1.2,
                    zorder=3,
                )
            )
        else:
            ax.add_patch(
                Rectangle(
                    (x - TW / 2 - 0.02, y - TH / 2),
                    TW + 0.04,
                    TH,
                    fc="black",
                    ec="black",
                    lw=1.0,
                    zorder=3,
                )
            )
        dx, dy = tlabel_offset.get(code, (0.0, 0.0))
        if style == "formal":
            lines = [t.delay.formal_label(), f"{t.priority}, {t.prob:g}"]
        else:
            lines = [t.delay.editor_label(), f"b={t.buffer}"]
        mode = tlabel_mode.get(code, "top")
        fs2 = font * 0.92
        if mode == "top":
            ax.text(
                x + dx,
                y + TH / 2 + 0.12 + dy,
                t.name,
                ha="center",
                va="bottom",
                fontsize=font,
                family=family,
                zorder=4,
            )
            ax.text(
                x + dx,
                y - TH / 2 - 0.1,
                "\n".join(lines),
                ha="center",
                va="top",
                fontsize=fs2,
                family=family,
                linespacing=1.25,
                zorder=4,
            )
        elif mode in ("right", "left"):
            sgn = 1 if mode == "right" else -1
            ha = "left" if mode == "right" else "right"
            ax.text(
                x + sgn * (TW / 2 + 0.15) + dx,
                y + 0.05 + dy,
                t.name,
                ha=ha,
                va="bottom",
                fontsize=font,
                family=family,
                zorder=4,
            )
            ax.text(
                x + sgn * (TW / 2 + 0.15) + dx,
                y - 0.02 + dy,
                "\n".join(lines),
                ha=ha,
                va="top",
                fontsize=fs2,
                family=family,
                linespacing=1.25,
                zorder=4,
            )
        elif mode == "below":
            ax.text(
                x + dx,
                y - TH / 2 - 0.1 + dy,
                "\n".join([t.name] + lines),
                ha="center",
                va="top",
                fontsize=fs2,
                family=family,
                linespacing=1.25,
                zorder=4,
            )
        elif mode == "above":
            ax.text(
                x + dx,
                y + TH / 2 + 0.1 + dy,
                "\n".join([t.name] + lines),
                ha="center",
                va="bottom",
                fontsize=fs2,
                family=family,
                linespacing=1.25,
                zorder=4,
            )
        elif mode == "split":
            ax.text(
                x - 0.15 + dx,
                y + TH / 2 - 0.05 + dy,
                t.name,
                ha="right",
                va="bottom",
                fontsize=font,
                family=family,
                zorder=4,
            )
            ax.text(
                x,
                y - TH / 2 - 0.1,
                "\n".join(lines),
                ha="center",
                va="top",
                fontsize=fs2,
                family=family,
                linespacing=1.25,
                zorder=4,
            )
        elif mode == "splitdown":
            ax.text(
                x + dx,
                y + TH / 2 + 0.12,
                t.name,
                ha="center",
                va="bottom",
                fontsize=font,
                family=family,
                zorder=4,
            )
            ax.text(
                x - TW / 2 - 0.5,
                y - 0.05 + dy,
                "\n".join(lines),
                ha="right",
                va="top",
                fontsize=fs2,
                family=family,
                linespacing=1.25,
                zorder=4,
            )

    xs = [v[0] for v in pos.values()]
    ys = [v[1] for v in pos.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 1.4, max(ys) + 1.1)
    if title:
        ax.set_title(title, fontsize=font + 1, family=family)
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return fig


def _rot(c, o, rad):
    ang = math.atan(rad * 2.0)
    dx, dy = o[0] - c[0], o[1] - c[1]
    ca, sa = math.cos(-ang), math.sin(-ang)
    return c[0] + dx * ca - dy * sa, c[1] + dx * sa + dy * ca
