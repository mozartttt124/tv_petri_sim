from __future__ import annotations

import math
from collections import deque
from typing import Callable, Iterable, List, Optional

from .distributions import Delay, Const

INF = math.inf


class Entity:

    __slots__ = (
        "id",
        "t_arrival",
        "t_exit",
        "busy_time",
        "n_inspections",
        "n_adjustments",
        "t_wait_insp",
        "t_wait_adj",
        "t_wait_extra",
        "_t_enter",
    )

    def __init__(self, ident: int, t: float):
        self.id = ident
        self.t_arrival = t
        self.t_exit = INF
        self.busy_time = 0.0
        self.n_inspections = 0
        self.n_adjustments = 0
        self.t_wait_insp = 0.0
        self.t_wait_adj = 0.0
        self.t_wait_extra = 0.0
        self._t_enter = t

    @property
    def sojourn(self) -> float:
        return self.t_exit - self.t_arrival

    def __repr__(self) -> str:
        return f"TV#{self.id}"


class Place:

    def __init__(
        self,
        name: str,
        init: int = 0,
        entity: bool = False,
        sink: bool = False,
        short: str = "",
    ):
        self.name = name
        self.short = short or name
        self.entity = entity or sink
        self.sink = sink
        self.init = int(init)
        self.on_enter: Optional[Callable[[float, Entity], None]] = None
        self.reset()

    def reset(self) -> None:
        self._count = self.init
        self.items: deque = deque()
        self.total_in = 0
        self.integral = 0.0
        self.max_mark = self.init
        self.min_mark = self.init

    @property
    def mark(self) -> int:
        if self.sink:
            return self._count
        return len(self.items) if self.entity else self._count

    def take(self, k: int, t: float) -> List[Entity]:
        if self.entity and not self.sink:
            return [self.items.popleft() for _ in range(k)]
        self._count -= k
        return []

    def put(self, k: int, entities: Iterable[Entity], t: float) -> None:
        self.total_in += k
        if self.sink:
            self._count += k
            if self.on_enter is not None:
                for e in entities:
                    self.on_enter(t, e)
        elif self.entity:
            ents = list(entities)
            if len(ents) != k:
                raise RuntimeError(
                    f"Позиція '{self.name}': очікувалось {k} маркерів-сутностей, отримано {len(ents)}"
                )
            for e in ents:
                e._t_enter = t
                self.items.append(e)
        else:
            self._count += k
        m = self.mark
        if m > self.max_mark:
            self.max_mark = m

    def __repr__(self) -> str:
        return f"P({self.name}={self.mark})"


class Arc:

    def __init__(self, place: Place, k: int = 1, inhibitor: bool = False):
        if k < 1:
            raise ValueError("Кратність дуги має бути >= 1")
        self.place = place
        self.k = int(k)
        self.inhibitor = inhibitor


class Transition:

    def __init__(
        self,
        name: str,
        delay: Delay | float = 0.0,
        priority: int = 0,
        prob: float = 1.0,
        creates_entities: bool = False,
        short: str = "",
    ):
        self.name = name
        self.short = short or name
        self.delay: Delay = delay if isinstance(delay, Delay) else Const(delay)
        self.priority = int(priority)
        self.prob = float(prob)
        self.creates_entities = creates_entities
        self.ins: List[Arc] = []
        self.outs: List[Arc] = []
        self.on_in: Optional[Callable[[float, List[Entity], float], None]] = None
        self.on_out: Optional[Callable[[float, List[Entity]], None]] = None
        self.reset()

    def reset(self) -> None:
        self.channels: List[list] = []
        self.n_in = 0
        self.n_out = 0
        self.integral = 0.0
        self.max_busy = 0

    def add_input(
        self, place: Place, k: int = 1, inhibitor: bool = False
    ) -> "Transition":
        self.ins.append(Arc(place, k, inhibitor))
        return self

    def add_output(self, place: Place, k: int = 1) -> "Transition":
        self.outs.append(Arc(place, k))
        return self

    @property
    def buffer(self) -> int:
        return len(self.channels)

    def next_time(self) -> float:
        if not self.channels:
            return INF
        return min(c[0] for c in self.channels)

    def is_enabled(self) -> bool:
        for a in self.ins:
            m = a.place.mark
            if a.inhibitor:
                if m > 0:
                    return False
            elif m < a.k:
                return False
        return True

    def fire_in(
        self, t: float, rng, new_entity: Callable[[float], Entity]
    ) -> float:
        ents: List[Entity] = []
        for a in self.ins:
            if not a.inhibitor:
                ents.extend(a.place.take(a.k, t))
        d = self.delay.sample(rng)
        for e in ents:
            e.busy_time += d
        self.channels.append([t + d, ents])
        if len(self.channels) > self.max_busy:
            self.max_busy = len(self.channels)
        self.n_in += 1
        if self.on_in is not None:
            self.on_in(t, ents, d)
        return d

    def fire_out(self, t: float, new_entity: Callable[[float], Entity]) -> int:
        due = [c for c in self.channels if c[0] <= t]
        if not due:
            return 0
        self.channels = [c for c in self.channels if c[0] > t]
        for _, ents in due:
            self.n_out += 1
            produced: List[Entity] = []
            for a in self.outs:
                if a.place.entity:
                    if self.creates_entities:
                        batch = [new_entity(t) for _ in range(a.k)]
                    else:
                        batch, ents = ents[: a.k], ents[a.k :]
                    produced.extend(batch)
                    a.place.put(a.k, batch, t)
                else:
                    a.place.put(a.k, (), t)
            if self.on_out is not None:
                self.on_out(t, produced)
        return len(due)

    def __repr__(self) -> str:
        return f"T({self.name}, b={self.buffer})"
