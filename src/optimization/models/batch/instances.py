"""Test instances for 1 | s_j, B | Cmax (Trindade et al., 2021)."""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Instance:
    p: list[int]      # p[j], processing time of job j
    s: list[int]      # s[j], size of job j
    B: int = 10       # machine capacity
    name: str = ""

    def __post_init__(self) -> None:
        if len(self.p) != len(self.s):
            raise ValueError("p and s must have the same length")
        if any(not 0 < sj <= self.B for sj in self.s):
            raise ValueError("every job size must satisfy 0 < s_j <= B")
        if any(pj <= 0 for pj in self.p):
            raise ValueError("processing times must be positive")

    @property
    def n(self) -> int:
        return len(self.s)


def example_fig4() -> Instance:
    """Rebuilt from Figs. 4-5 of the paper. Cmax = 24.

    Sizes are read from the figures. The paper does not list each job's
    processing time, so each job gets the time of its batch in Fig. 4
    (an assumption). Under it, Cmax = 24 is optimal.
    """
    return Instance(
        p=[3, 3, 3, 3, 3, 4, 5, 4, 4, 4, 4, 5, 5, 5, 5],
        s=[2, 1, 2, 1, 2, 3, 2, 1, 1, 2, 3, 3, 1, 2, 2],
        B=5,
        name="example_fig4",
    )


def _uniform(n: int, p_range: tuple[int, int], s_range: tuple[int, int],
             B: int, seed: int | None, name: str) -> Instance:
    # The paper says values are "randomly selected"; discrete uniform is assumed.
    rng = random.Random(seed)
    return Instance(
        p=[rng.randint(*p_range) for _ in range(n)],
        s=[rng.randint(*s_range) for _ in range(n)],
        B=B,
        name=name,
    )


CHEN_P = {"p1": (1, 10), "p2": (1, 20)}                              # Table 3
MUTER_P = {"p1": (1, 10), "p2": (1, 20), "p3": (1, 100)}             # Table 6
SIZE_DIST = {"s1": (1, 10), "s2": (2, 4), "s3": (4, 8)}              # Tables 3, 6


def chen_instance(n: int, p: str = "p1", s: str = "s1",
                  seed: int | None = None) -> Instance:
    """Chen et al. (2011) settings, B = 10 (Table 3)."""
    return _uniform(n, CHEN_P[p], SIZE_DIST[s], 10, seed,
                    f"chen_n{n}_{p}{s}_seed{seed}")


def muter_instance(n: int, p: str = "p1", s: str = "s1",
                   seed: int | None = None) -> Instance:
    """Muter (2020) settings, B = 10 (Table 6)."""
    return _uniform(n, MUTER_P[p], SIZE_DIST[s], 10, seed,
                    f"muter_n{n}_{p}{s}_seed{seed}")


def new_instance(n: int, B: int = 20, p: str = "p1", s: str = "s1",
                 seed: int | None = None) -> Instance:
    """New settings of the paper (Table 9). B >= 500 uses only s1."""
    p_range = {"p1": (1, 20), "p2": (1, n)}[p]
    s_range = {"s1": (1, B),
               "s2": (B // 5, 2 * B // 5),
               "s3": (2 * B // 5, 4 * B // 5)}[s]
    return _uniform(n, p_range, s_range, B, seed,
                    f"new_n{n}_B{B}_{p}{s}_seed{seed}")


INSTANCES = {
    "example_fig4": example_fig4,
}


def get(name: str) -> Instance:
    return INSTANCES[name]()