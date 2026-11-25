from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence

from .elements import Entity, Place, Transition, INF


class PetriNet:

    def __init__(
        self, name: str, places: Sequence[Place], transitions: Sequence[Transition]
    ):
        self.name = name
        self.places: List[Place] = list(places)
        self.transitions: List[Transition] = list(transitions)
        self._p = {p.name: p for p in self.places}
        self._t = {t.name: t for t in self.transitions}
        self._check()

    def _check(self) -> None:
        names = [p.name for p in self.places]
        if len(names) != len(set(names)):
            raise ValueError("Назви позицій мають бути унікальними")
        for tr in self.transitions:
            for a in tr.ins + tr.outs:
                if a.place not in self.places:
                    raise ValueError(
                        f"Перехід '{tr.name}' з'єднаний з позицією поза мережею"
                    )

    def place(self, name: str) -> Place:
        return self._p[name]

    def transition(self, name: str) -> Transition:
        return self._t[name]

    def reset(self) -> None:
        for p in self.places:
            p.reset()
        for t in self.transitions:
            t.reset()

    def marking(self) -> List[int]:
        return [p.mark for p in self.places]


class Simulator:

    def __init__(
        self,
        net: PetriNet,
        seed: Optional[int] = None,
        trace: bool = False,
        trace_limit: int = 200,
    ):
        self.net = net
        self.rng = random.Random(seed)
        self.trace_enabled = trace
        self.trace_limit = trace_limit
        self.trace: List[dict] = []
        self.t = 0.0
        self.t_warm = 0.0
        self.n_events = 0
        self._next_id = 0
        self.entities_created = 0

    def new_entity(self, t: float) -> Entity:
        self._next_id += 1
        self.entities_created += 1
        return Entity(self._next_id, t)

    def _log(self, kind: str, tr: Transition) -> None:
        if self.trace_enabled and len(self.trace) < self.trace_limit:
            self.trace.append(
                {
                    "t": self.t,
                    "kind": kind,
                    "transition": tr.name,
                    "marking": self.net.marking(),
                    "buffers": [x.buffer for x in self.net.transitions],
                }
            )

    def _choose(self, enabled: List[Transition]) -> Transition:
        if len(enabled) == 1:
            return enabled[0]
        top = max(tr.priority for tr in enabled)
        group = [tr for tr in enabled if tr.priority == top]
        if len(group) == 1:
            return group[0]
        total = sum(tr.prob for tr in group)
        if total <= 0:
            return self.rng.choice(group)
        r = self.rng.random() * total
        acc = 0.0
        for tr in group:
            acc += tr.prob
            if r < acc:
                return tr
        return group[-1]

    def _fire_outputs(self) -> None:
        due = [tr for tr in self.net.transitions if tr.next_time() <= self.t]
        self.rng.shuffle(due)
        for tr in due:
            n = tr.fire_out(self.t, self.new_entity)
            if n:
                self.n_events += n
                self._log("вихід", tr)

    def _fire_inputs(self) -> None:
        trs = self.net.transitions
        while True:
            enabled = [tr for tr in trs if tr.is_enabled()]
            if not enabled:
                break
            tr = self._choose(enabled)
            tr.fire_in(self.t, self.rng, self.new_entity)
            self._log("вхід", tr)

    def _reset_extremes(self) -> None:
        for p in self.net.places:
            p.max_mark = p.mark
        for tr in self.net.transitions:
            tr.max_busy = len(tr.channels)

    def _collect(self, t0: float, t1: float) -> None:
        if t1 <= self.t_warm:
            return
        a = t0 if t0 > self.t_warm else self.t_warm
        dt = t1 - a
        if dt <= 0:
            return
        for p in self.net.places:
            p.integral += p.mark * dt
        for tr in self.net.transitions:
            tr.integral += len(tr.channels) * dt

    def run(
        self,
        t_mod: float,
        t_warm: float = 0.0,
        observe_every: float = 0.0,
        observer: Optional[Callable[[float, "Simulator"], None]] = None,
    ) -> "Simulator":
        self.net.reset()
        self._next_id = 0
        self.entities_created = 0
        if getattr(self.net, "on_reset", None) is not None:
            self.net.on_reset(self)
        self.t = 0.0
        self.t_warm = t_warm
        self.t_mod = t_mod
        self.trace.clear()
        self.n_events = 0
        next_obs = observe_every if (observer and observe_every > 0) else INF

        warm_done = t_warm <= 0.0
        self._fire_inputs()
        while True:
            t_next = min(tr.next_time() for tr in self.net.transitions)
            if t_next > t_mod:
                t_next = t_mod
            while next_obs <= t_next:
                self._collect(self.t, next_obs)
                self.t = next_obs
                observer(next_obs, self)
                next_obs += observe_every
            if not warm_done and t_next >= t_warm:
                self._reset_extremes()
                warm_done = True
            self._collect(self.t, t_next)
            self.t = t_next
            if self.t >= t_mod:
                break
            self._fire_outputs()
            self._fire_inputs()
        return self

    @property
    def t_obs(self) -> float:
        return max(self.t_mod - self.t_warm, 1e-12)

    def mean_mark(self, place_name: str) -> float:
        return self.net.place(place_name).integral / self.t_obs

    def mean_busy(self, transition_name: str) -> float:
        return self.net.transition(transition_name).integral / self.t_obs
