"""Improved MILP models of Liao & Liao (2008) for F2 | p-batch, s_j | Cmax."""
from __future__ import annotations

import gurobipy as gp
from gurobipy import GRB

from .base import Batch, Flowshop, M, Result
from .instances import Instance


class Liao2008(Flowshop):
    """Liao & Liao (2008) formulation, batch-indexed (b is also the sequence)."""

    name = "liao_2008"

    def build_model(
        self,
        inst: Instance,
        n_batches: int | None = None,
        env: gp.Env | None = None,
    ) -> tuple[gp.Model, dict]:
        """Return (model, vars). n_batches defaults to n (one slot per job)."""
        nb = n_batches or inst.n
        J, B = range(inst.n), range(nb)
        p, s = inst.p, inst.s

        mdl = gp.Model("liao_2008", env=env)

        # Decision variable X_jb in {0,1}: 1 if job j is in batch b                (13')
        # Batch index b is also the batch's sequence position (Sec. 2.2, p. 1256).
        X = mdl.addVars(J, B, vtype=GRB.BINARY, name="X")
        # Dependent variable P_bm >= 0: processing time of batch b on machine m    (14')
        P = mdl.addVars(B, M, name="P")

        # C_bm >= 0: completion time of batch b on machine m                       (14')
        C = mdl.addVars(B, M, name="C")
        Cmax = mdl.addVar(name="Cmax")

        # (1')  min Cmax
        mdl.setObjective(Cmax, GRB.MINIMIZE)

        # (2')  sum_b X_jb = 1, for all j
        #       Each job is assigned to exactly one batch.
        mdl.addConstrs((X.sum(j, "*") == 1 for j in J), "assign")

        # (3')  sum_j s_j X_jb <= S_min, for all b
        #       Batch capacity. The same batch runs on both machines, so the smaller
        #       capacity S_min = min(S_1, S_2) applies.
        mdl.addConstrs(
            (gp.quicksum(s[j] * X[j, b] for j in J) <= inst.Smin for b in B),
            "cap",
        )

        # (4')  P_bm >= p_jm X_jb, for all j, b, m
        #       Batch time is at least that of every job in it, i.e. P_bm = max_{j in b} p_jm
        #       at the optimum (minimisation pushes P_bm down).
        mdl.addConstrs(
            (P[b, m] >= p[m][j] * X[j, b] for j in J for b in B for m in M),
            "ptime",
        )

        # (5')  C_b1 = sum_{k=1..b} P_k1, for all b
        #       M1 never idles: completion times on M1 are cumulative sums.
        mdl.addConstrs(
            (C[b, 1] == gp.quicksum(P[k, 1] for k in range(b + 1)) for b in B),
            "C_M1",
        )

        # (6')  C_12 = C_11 + P_12
        #       The first batch starts on M2 as soon as it leaves M1.
        mdl.addConstr(C[0, 2] == C[0, 1] + P[0, 2], "C_M2_first")

        # (10') C_b2 >= C_{b-1,2} + P_b2, for all b in B \ {1}
        #       M2 processes one batch at a time, in sequence.
        mdl.addConstrs(
            (C[b, 2] >= C[b - 1, 2] + P[b, 2] for b in B if b > 0), "C_M2_seq"
        )

        # (11') C_b2 - C_b1 >= P_b2, for all b
        #       Flow precedence: a batch starts on M2 only after it finishes on M1.
        mdl.addConstrs((C[b, 2] - C[b, 1] >= P[b, 2] for b in B), "flow")

        # (12') Cmax >= C_n2
        #       Makespan = completion of the last batch position on M2.
        mdl.addConstr(Cmax >= C[nb - 1, 2], "makespan")

        v = {"X": X, "P": P, "C": C, "Cmax": Cmax}
        return mdl, v

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[Batch]:
        """Rebuild the schedule from the batch order and processing times.

        The model's C_b2 only lower-bounds completion, so it can carry slack;
        walking the batch positions gives the actual M1 -> M2 timing.
        """
        X, P = v["X"], v["P"]
        nb = n_batches or inst.n
        return self._schedule(
            range(nb),
            lambda b: [j for j in range(inst.n) if X[j, b].X > 0.5],
            lambda b: (P[b, 1].X, P[b, 2].X),
        )


_model = Liao2008()


def build_model(
    inst: Instance,
    n_batches: int | None = None,
    env: gp.Env | None = None,
) -> tuple[gp.Model, dict]:
    return _model.build_model(inst, n_batches, env)


def solve(
    inst: Instance,
    n_batches: int | None = None,
    time_limit: float = 600,
    verbose: bool = False,
    **params,
) -> Result:
    """Build + optimize."""
    return _model.solve(inst, n_batches, time_limit, verbose, **params)
