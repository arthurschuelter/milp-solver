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
        return self.n

    @property
    def M(self) -> int:
        return len(self.S)

    @property
    def Smin(self) -> int:
        return min(self.S)


def example1() -> Instance:
    """
    Table 1 of the paper. 
    - Jobs = 10
    - Optimal Cmax = 45.
    """
    return Instance(
        p={1: [10, 2, 6, 15, 7, 9, 3, 10, 10, 6],
           2: [14, 9, 10, 1, 12, 4, 5, 8, 5, 9]},
        s=[5, 2, 3, 4, 5, 3, 5, 1, 4, 4],
        S=(10, 10),
        name="example1",
    )


def example2() -> Instance:
    """
    Random instance 2.
     - Jobs = 13
     - Optimal Cmax = 155.
    """
    return Instance(
        p={1: [4, 6, 6, 24, 11, 48, 43, 20, 17, 39, 14, 39, 3],
           2: [38, 44, 11, 28, 41, 26, 47, 33, 24, 35, 29, 33, 18]},
        s=[1, 7, 1, 3, 4, 3, 4, 4, 5, 2, 5, 2, 2],
        S=(12, 12),
        name="example2",
    )


def example3() -> Instance:
    """
    Random instance 3.
     - Jobs = 20
     - Optimal Cmax = 240.
    """
    return Instance(
        p={1: [11, 37, 46, 19, 4, 37, 28, 11, 4, 46, 46, 19, 11, 37, 28, 4, 4, 28, 37, 28],
           2: [40, 13, 22, 13, 31, 13, 40, 22, 49, 5, 40, 22, 31, 13, 40, 22, 49, 13, 40, 31]},
        s=[5, 3, 5, 7, 4, 7, 2, 2, 7, 5, 3, 4, 4, 6, 6, 2, 4, 3, 4, 2],
        S=(12, 12),
        name="example3",
    )


def example4() -> Instance:
    """
    Random instance 4.
     - Jobs = 25
     - Optimal Cmax = 280.
    """
    return Instance(
        p={1: [11, 20, 31, 11, 20, 31, 20, 11, 11, 31, 20, 20, 11, 20, 43, 11, 11, 31, 31, 3, 11, 20, 20, 20, 20],
           2: [47, 14, 14, 5, 47, 24, 47, 14, 24, 24, 24, 24, 35, 5, 14, 24, 35, 24, 24, 14, 35, 14, 47, 14, 47]},
        s=[7, 6, 5, 7, 8, 6, 3, 3, 2, 7, 4, 8, 8, 3, 6, 7, 6, 3, 5, 3, 6, 3, 2, 5, 5],
        S=(14, 14),
        name="example4",
    )


def example_m3_1() -> Instance:
    """Three-machine instance 1.

    Jobs = 5, homogeneous capacities.
    Optimal Cmax = 19.
    """
    return Instance(
        p={1: [6, 4, 3, 5, 2],
           2: [3, 5, 4, 2, 6],
           3: [4, 2, 6, 3, 5]},
        s=[4, 3, 5, 2, 3],
        S=(10, 10, 10),
        name="example_m3_1",
    )


def example_m3_2() -> Instance:
    """Three-machine instance 2.

    Jobs = 6, machine-dependent capacities.
    Optimal Cmax = 21.
    """
    return Instance(
        p={1: [5, 3, 7, 2, 4, 6],
           2: [4, 6, 2, 5, 3, 2],
           3: [6, 2, 4, 3, 7, 1]},
        s=[3, 4, 2, 5, 1, 3],
        S=(11, 9, 10),
        name="example_m3_2",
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


def random_m3_instance(n: int, dist: str = "I", seed: int | None = None,
                       S: tuple[int, int, int] = (10, 10, 10)) -> Instance:
    """Three-machine Uzsoy-style generator: p ~ U[1,100], s ~ U[amin, amax]."""
    rng = random.Random(seed)
    lo, hi = SIZE_DIST[dist]
    return Instance(
        p={m: [rng.randint(1, 100) for _ in range(n)] for m in (1, 2, 3)},
        s=[rng.randint(lo, hi) for _ in range(n)],
        S=S,
        name=f"rand_m3_n{n}_{dist}_s{seed}",
    )


INSTANCES = {
    "example1": example1,
    "example2": example2,
    "example3": example3,
    "example4": example4,
    "example_m3_1": example_m3_1,
    "example_m3_2": example_m3_2,
}


def get(name: str) -> Instance:
    return INSTANCES[name]()