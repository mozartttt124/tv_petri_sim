from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, asdict, field
from typing import Callable, Dict, List, Optional

from petrinet import Const, Unif, Place, Transition, PetriNet, Simulator


@dataclass
class TVParams:
    arr_a: float = 3.5
    arr_b: float = 7.5
    insp_a: float = 6.0
    insp_b: float = 12.0
    adj_a: float = 20.0
    adj_b: float = 40.0
    p_fail: float = 0.15
    n_controllers: int = 2
    n_adjusters: int = 1
    batch: int = 1
    p_direct: float = 0.0
    extra_stage: bool = False
    extra_time: float = 5.0
    extra_reduction: float = (
        0.1
    )
    n_extra: int = 1
    init_q_insp: int = 0
    init_q_adj: int = 0

    @property
    def p_fail_eff(self) -> float:
        p = self.p_fail - (self.extra_reduction if self.extra_stage else 0.0)
        return min(max(p, 0.0), 1.0)

    def label(self) -> str:
        parts = []
        if self.batch != 1:
            parts.append(f"мод.1 (по {self.batch})")
        if self.p_direct > 0:
            parts.append(f"мод.2 ({self.p_direct:.0%} прямо)")
        if self.extra_stage:
            parts.append("мод.3 (дод. контроль)")
        return ", ".join(parts) if parts else "базова"


P_GEN, P_QUEUE, P_CTRL, P_CHECKED, P_PACK = "P1", "P2", "P3", "P4", "P5"
P_QADJ, P_ADJ, P_ADJUSTED, P_PACK2, P_QEXTRA, P_EXTRA = (
    "P6",
    "P7",
    "P8",
    "P9",
    "P10",
    "P11",
)
T_ARR, T_INSP, T_OK, T_FAIL, T_ADJ, T_DIRECT, T_RECHECK, T_EXTRA = (
    "T1",
    "T2",
    "T3",
    "T4",
    "T5",
    "T6",
    "T7",
    "T8",
)

TITLES = {
    P_GEN: "Генератор",
    P_QUEUE: "Черга на контроль",
    P_CTRL: "Вільні контролери",
    P_CHECKED: "Перевірено",
    P_PACK: "Упаковування",
    P_QADJ: "Черга на налаштування",
    P_ADJ: "Вільний настроювач",
    P_ADJUSTED: "Налаштовано",
    P_PACK2: "Упаковування після налаштування",
    P_QEXTRA: "Черга на дод. контроль",
    P_EXTRA: "Вільний дод. контролер",
    T_ARR: "Надходження",
    T_INSP: "Контроль",
    T_OK: "Пройшов контроль",
    T_FAIL: "Не пройшов контроль",
    T_ADJ: "Налаштування",
    T_DIRECT: "Прямо на упаковування",
    T_RECHECK: "На повторний контроль",
    T_EXTRA: "Додатковий контроль",
}


class Recorder:

    def __init__(self):
        self.t_warm = 0.0
        self.sojourn: List[float] = []
        self.busy: List[float] = []
        self.n_insp: List[int] = []
        self.n_adj: List[int] = []
        self.wait_insp: List[float] = []
        self.wait_adj: List[float] = []
        self.wait_extra: List[float] = []
        self.t_exit: List[float] = []
        self.done_total = 0

    def on_exit(self, t: float, e) -> None:
        e.t_exit = t
        self.done_total += 1
        if t >= self.t_warm:
            self.sojourn.append(e.t_exit - e.t_arrival)
            self.busy.append(e.busy_time)
            self.n_insp.append(e.n_inspections)
            self.n_adj.append(e.n_adjustments)
            self.wait_insp.append(e.t_wait_insp)
            self.wait_adj.append(e.t_wait_adj)
            self.wait_extra.append(e.t_wait_extra)
            self.t_exit.append(t)


def build_net(prm: TVParams, rec: Optional[Recorder] = None) -> PetriNet:
    rec = rec or Recorder()
    p = TITLES
    P1 = Place(p[P_GEN], 1, short=P_GEN)
    P2 = Place(p[P_QUEUE], 0, entity=True, short=P_QUEUE)
    P3 = Place(p[P_CTRL], prm.n_controllers, short=P_CTRL)
    P4 = Place(p[P_CHECKED], 0, entity=True, short=P_CHECKED)
    P5 = Place(p[P_PACK], 0, sink=True, short=P_PACK)
    P6 = Place(p[P_QADJ], 0, entity=True, short=P_QADJ)
    P7 = Place(p[P_ADJ], prm.n_adjusters, short=P_ADJ)
    places = [P1, P2, P3, P4, P5, P6, P7]
    P5.on_enter = rec.on_exit

    T1 = Transition(
        p[T_ARR],
        Unif.from_bounds(prm.arr_a, prm.arr_b),
        creates_entities=True,
        short=T_ARR,
    )
    T2 = Transition(
        p[T_INSP], Unif.from_bounds(prm.insp_a, prm.insp_b), short=T_INSP
    )
    pf = prm.p_fail_eff
    T3 = Transition(p[T_OK], Const(0), priority=0, prob=1 - pf, short=T_OK)
    T4 = Transition(p[T_FAIL], Const(0), priority=0, prob=pf, short=T_FAIL)
    T5 = Transition(p[T_ADJ], Unif.from_bounds(prm.adj_a, prm.adj_b), short=T_ADJ)
    transitions = [T1, T2, T3, T4, T5]

    T1.add_input(P1).add_output(P1)
    if prm.extra_stage:
        P10 = Place(p[P_QEXTRA], 0, entity=True, short=P_QEXTRA)
        P11 = Place(p[P_EXTRA], prm.n_extra, short=P_EXTRA)
        T8 = Transition(p[T_EXTRA], Const(prm.extra_time), short=T_EXTRA)
        T1.add_output(P10, prm.batch)
        T8.add_input(P10).add_input(P11).add_output(P11).add_output(P2)
        places += [P10, P11]
        transitions.append(T8)
    else:
        T1.add_output(P2, prm.batch)

    T2.add_input(P2).add_input(P3).add_output(P3).add_output(P4)
    T3.add_input(P4).add_output(P5)
    T4.add_input(P4).add_output(P6)
    T5.add_input(P6).add_input(P7).add_output(P7)
    if prm.p_direct > 0:
        P8 = Place(p[P_ADJUSTED], 0, entity=True, short=P_ADJUSTED)
        P9 = Place(p[P_PACK2], 0, sink=True, short=P_PACK2)
        P9.on_enter = rec.on_exit
        T6 = Transition(p[T_DIRECT], Const(0), prob=prm.p_direct, short=T_DIRECT)
        T7 = Transition(
            p[T_RECHECK], Const(0), prob=1 - prm.p_direct, short=T_RECHECK
        )
        T5.add_output(P8)
        T6.add_input(P8).add_output(P9)
        T7.add_input(P8).add_output(P2)
        places += [P8, P9]
        transitions += [T6, T7]
    else:
        T5.add_output(P2)

    def on_insp(t, ents, d):
        for e in ents:
            e.n_inspections += 1
            e.t_wait_insp += t - e._t_enter

    def on_adj(t, ents, d):
        for e in ents:
            e.n_adjustments += 1
            e.t_wait_adj += t - e._t_enter

    def on_extra(t, ents, d):
        for e in ents:
            e.t_wait_extra += t - e._t_enter

    T2.on_in = on_insp
    T5.on_in = on_adj
    if prm.extra_stage:
        T8.on_in = on_extra
    net = PetriNet(f"B16: {prm.label()}", places, transitions)

    def on_reset(sim):
        P2.items.extend(sim.new_entity(0.0) for _ in range(prm.init_q_insp))
        for _ in range(prm.init_q_adj):
            e = sim.new_entity(0.0)
            e.n_inspections = 1
            P6.items.append(e)
        P2.max_mark, P6.max_mark = P2.mark, P6.mark

    net.on_reset = on_reset
    net.recorder = rec
    net.params = prm
    return net


def _by_short(net: PetriNet):
    ps = {p.short: p for p in net.places}
    ts = {t.short: t for t in net.transitions}
    return ps, ts


def summarize(sim: Simulator) -> Dict[str, float]:
    net = sim.net
    prm: TVParams = net.params
    rec: Recorder = net.recorder
    ps, ts = _by_short(net)
    T = sim.t_obs
    n = len(rec.sojourn)
    res: Dict[str, float] = {"T_mod": sim.t_mod, "T_warm": sim.t_warm, "n_done": n}
    if n:
        res["W_mean"] = statistics.fmean(rec.sojourn)
        res["W_std"] = statistics.stdev(rec.sojourn) if n > 1 else 0.0
        res["W_min"] = min(rec.sojourn)
        res["W_max"] = max(rec.sojourn)
        res["S_mean"] = statistics.fmean(rec.busy)
        res["Wq_insp"] = statistics.fmean(rec.wait_insp)
        res["Wq_adj"] = statistics.fmean(rec.wait_adj)
        res["Wq_extra"] = statistics.fmean(rec.wait_extra)
        res["insp_per_tv"] = statistics.fmean(rec.n_insp)
        res["adj_per_tv"] = statistics.fmean(rec.n_adj)
        res["share_returned"] = sum(1 for x in rec.n_adj if x > 0) / n
    else:
        for k in (
            "W_mean",
            "W_std",
            "W_min",
            "W_max",
            "S_mean",
            "Wq_insp",
            "Wq_adj",
            "Wq_extra",
            "insp_per_tv",
            "adj_per_tv",
            "share_returned",
        ):
            res[k] = math.nan
    res["throughput"] = n / T
    res["U_ctrl"] = ts[T_INSP].integral / (
        prm.n_controllers * T
    )
    res["U_adj"] = ts[T_ADJ].integral / (
        prm.n_adjusters * T
    )
    res["Lq_insp"] = ps[P_QUEUE].integral / T
    res["Lq_adj"] = ps[P_QADJ].integral / T
    res["Lq_insp_max"] = ps[P_QUEUE].max_mark
    res["Lq_adj_max"] = ps[P_QADJ].max_mark
    L = 0.0
    for p in net.places:
        if p.entity and not p.sink:
            L += p.integral / T
    for key in (T_INSP, T_ADJ, T_EXTRA):
        if key in ts:
            L += ts[key].integral / T
    res["L_system"] = L
    res["in_system_end"] = sum(
        p.mark for p in net.places if p.entity and not p.sink
    ) + sum(len(ts[k].channels) for k in (T_INSP, T_ADJ, T_EXTRA) if k in ts)
    if T_EXTRA in ts:
        res["U_extra"] = ts[T_EXTRA].integral / (prm.n_extra * T)
        res["Lq_extra"] = ps[P_QEXTRA].integral / T
    else:
        res["U_extra"] = math.nan
        res["Lq_extra"] = math.nan
    res["arrived"] = sim.entities_created
    if n:
        i = sim.rng.randrange(n)
        res["sample_W"] = rec.sojourn[i]
        res["sample_nadj"] = rec.n_adj[i]
        res["sample_busy"] = rec.busy[i]
    else:
        res["sample_W"] = res["sample_nadj"] = res["sample_busy"] = math.nan
    return res


def run_model(
    prm: TVParams,
    t_mod: float = 100_000.0,
    t_warm: float = 0.0,
    seed: Optional[int] = None,
    trace: bool = False,
    trace_limit: int = 200,
    observe_every: float = 0.0,
    observer: Optional[Callable] = None,
):
    rec = Recorder()
    rec.t_warm = t_warm
    net = build_net(prm, rec)
    sim = Simulator(net, seed=seed, trace=trace, trace_limit=trace_limit)
    sim.run(t_mod, t_warm, observe_every=observe_every, observer=observer)
    return summarize(sim), sim


def theory(prm: TVParams) -> Dict[str, float]:
    lam = prm.batch / (
        (prm.arr_a + prm.arr_b) / 2
    )
    p = prm.p_fail_eff
    q = prm.p_direct
    n_insp = 1.0 / (1.0 - p * (1.0 - q)) if p * (1 - q) < 1 else math.inf
    n_adj = p * n_insp
    s_insp = (prm.insp_a + prm.insp_b) / 2
    s_adj = (prm.adj_a + prm.adj_b) / 2
    out = {
        "lambda": lam,
        "insp_per_tv": n_insp,
        "adj_per_tv": n_adj,
        "rho_ctrl": lam * n_insp * s_insp / prm.n_controllers,
        "rho_adj": lam * n_adj * s_adj / prm.n_adjusters,
        "S_mean": n_insp * s_insp
        + n_adj * s_adj
        + (prm.extra_time if prm.extra_stage else 0.0),
    }
    if prm.extra_stage:
        out["rho_extra"] = lam * prm.extra_time / prm.n_extra
    return out


VARIANTS = {
    "base": TVParams(),
    "mod1": TVParams(batch=2),
    "mod2": TVParams(p_direct=0.4),
    "mod3": TVParams(extra_stage=True),
}
