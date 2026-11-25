from __future__ import annotations

import math
import random


class Delay:

    def sample(self, rng: random.Random) -> float:
        raise NotImplementedError

    @property
    def mean(self) -> float:
        raise NotImplementedError

    def formal_label(self) -> str:
        raise NotImplementedError

    def editor_label(self) -> str:
        raise NotImplementedError


def _num(x: float) -> str:
    return f"{x:g}"


class Const(Delay):

    def __init__(self, value: float = 0.0):
        if value < 0:
            raise ValueError("Затримка не може бути від'ємною")
        self.value = float(value)

    def sample(self, rng: random.Random) -> float:
        return self.value

    @property
    def mean(self) -> float:
        return self.value

    def formal_label(self) -> str:
        return _num(self.value)

    def editor_label(self) -> str:
        return f"t={self.value:.1f}"


class Unif(Delay):

    def __init__(self, mean: float, half_width: float):
        if half_width < 0 or mean - half_width < 0:
            raise ValueError("Некоректні параметри рівномірного розподілу")
        self.d = float(mean)
        self.s = float(half_width)

    @classmethod
    def from_bounds(cls, a: float, b: float) -> "Unif":
        return cls((a + b) / 2.0, (b - a) / 2.0)

    def sample(self, rng: random.Random) -> float:
        return self.d - self.s + 2.0 * self.s * rng.random()

    @property
    def mean(self) -> float:
        return self.d

    @property
    def std(self) -> float:
        return 2.0 * self.s / math.sqrt(12.0)

    def formal_label(self) -> str:
        return f"unif({_num(self.d)}, {_num(self.s)})"

    def editor_label(self) -> str:
        return f"t={self.d:.1f}(unif)"


class Exp(Delay):

    def __init__(self, mean: float):
        if mean <= 0:
            raise ValueError("Середнє значення має бути додатним")
        self.d = float(mean)

    def sample(self, rng: random.Random) -> float:
        return rng.expovariate(1.0 / self.d)

    @property
    def mean(self) -> float:
        return self.d

    def formal_label(self) -> str:
        return f"exp({_num(self.d)})"

    def editor_label(self) -> str:
        return f"t={self.d:.1f}(exp)"


class Norm(Delay):

    def __init__(self, mean: float, sd: float):
        self.d = float(mean)
        self.s = float(sd)

    def sample(self, rng: random.Random) -> float:
        while True:
            x = rng.gauss(self.d, self.s)
            if x >= 0:
                return x

    @property
    def mean(self) -> float:
        return self.d

    def formal_label(self) -> str:
        return f"norm({_num(self.d)}, {_num(self.s)})"

    def editor_label(self) -> str:
        return f"t={self.d:.1f}(norm)"
