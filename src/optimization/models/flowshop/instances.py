"""Shared test instances for the two-machine flow-shop batching models.
Models:
    - LLiao & Liao (2008)
    - Damodaran & Srihari (2004)

Problem: F2 | p-batch, s_j | Cmax
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Instance:
    p: dict[int, list[int]]        # p[m][j], m in {1, 2}
    s: list[int]                   # job sizes
    S: tuple[int, int] = (10, 10)  # machine capacities
    name: str = ""

    @property
    def n(self) -> int:
        return len(self.s)
    
    @property
    def K(self) -> int:
        return 10

    @property
    def M(self) -> int:
        return len(self.S)

    @property
    def Smin(self) -> int:
        return min(self.S)


def example1() -> Instance:
    """Table 1 of the paper. Optimal Cmax = 45."""
    return Instance(
        p={1: [10, 2, 6, 15, 7, 9, 3, 10, 10, 6],
           2: [14, 9, 10, 1, 12, 4, 5, 8, 5, 9]},
        s=[5, 2, 3, 4, 5, 3, 5, 1, 4, 4],
        S=(10, 10),
        name="example1",
    )


SIZE_DIST = {"I": (1, 5), "II": (4, 10), "III": (1, 10)}  # Table 3


def random_instance(n: int, dist: str = "I", seed: int | None = None,
                    S: tuple[int, int] = (10, 10)) -> Instance:
    """Uzsoy-style generator: p ~ U[1,100], s ~ U[amin, amax]."""
    rng = random.Random(seed)
    lo, hi = SIZE_DIST[dist]
    return Instance(
        p={m: [rng.randint(1, 100) for _ in range(n)] for m in (1, 2)},
        s=[rng.randint(lo, hi) for _ in range(n)],
        S=S,
        name=f"rand_n{n}_{dist}_s{seed}",
    )


INSTANCES = {
    "example1": example1,
}


def get(name: str) -> Instance:
    return INSTANCES[name]()