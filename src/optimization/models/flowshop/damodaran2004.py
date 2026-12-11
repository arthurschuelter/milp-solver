"""MILP models of Damodaran and Srihari (2004) for F2 | p-batch, s_j | Cmax."""
from __future__ import annotations

import gurobipy as gp
from gurobipy import GRB

from .base import Batch, Flowshop, Result
from .instances import Instance


class Damodaran2004(Flowshop):
    """Damodaran & Srihari (2004) formulation with explicit batch positions."""

    name = "damodaran_2004"

    def build_model(
        self,
        inst: Instance,
        n_batches: int | None = None,
        env: gp.Env | None = None,
    ) -> tuple[gp.Model, dict]:
        """Model 2-FS. Return (model, vars). n_batches defaults to n."""
        mdl = gp.Model("damodaran_2004", env=env)
        nb = n_batches or inst.n
        nk = inst.K

        # Sets
        J = range(inst.n)
        B = range(nb)
        M = range(1, inst.M + 1)
        K = range(inst.K)

        # Parameters
        p, s = inst.p, inst.s

        # Decision Variables
        X = mdl.addVars(J, B, vtype=GRB.BINARY, name="X")
        Z = mdl.addVars(B, K, vtype=GRB.BINARY, name="Z")

        # Dependent Variables
        Cmax = mdl.addVar(name="Cmax")
        P = mdl.addVars(B, M, name="P")
        C = mdl.addVars(K, M, name="C")
        Q = mdl.addVars(K, M, name="Q")

        # Constraints
        # (1) Minimize C_{max}
        mdl.setObjective(Cmax, GRB.MINIMIZE)

        # (2) \sum_{b \in B} X_{jb} = 1, \forall j \in J
        mdl.addConstrs(
            (gp.quicksum(X[j, b] for b in B) == 1 for j in J),
            "assign",
        )

        # (3) \sum_{j \in J} s_jX_{jb} \leq S_m, \forall b \in B, m \in M
        mdl.addConstrs(
            (gp.quicksum(s[j] * X[j, b] for j in J) <= inst.S[m - 1]
             for b in B for m in M),
            "capacity",
        )

        # (4) P_{bm} \geq p_{jm}X_{jb}
        mdl.addConstrs(
            (P[b, m] >= p[m][j] * X[j, b]
             for j in J for b in B for m in M),
            "p_time",
        )

        # (5) \sum_{k \in K} Z_{bk} = 1
        mdl.addConstrs(
            (gp.quicksum(Z[b, k] for k in K) == 1 for b in B),
            "z_position_batch",
        )

        # (6) \sum_{b \in B} Z_{bk} = 1
        mdl.addConstrs(
            (gp.quicksum(Z[b, k] for b in B) == 1 for k in K),
            "z_batch_position",
        )

        # (7) Q_{km} \geq P_{bm} + BigM(Z_{bk}-1), \forall b in B, k in K, m in M
        bigM = {m: max(p[m][j] for j in J) for m in M}
        mdl.addConstrs(
            (Q[k, m] >= P[b, m] - bigM[m] * (1 - Z[b, k])
             for b in B for k in K for m in M),
            "q_link",
        )

        # (8) C_{k1} = \sum_{k'=1}^{k}{Q_{k'1}}, \forall k in K
        mdl.addConstr(C[0, 1] == Q[0, 1], "C_m1_first")
        mdl.addConstrs(
            (C[k, 1] == C[k - 1, 1] + Q[k, 1] for k in K if k > 0),
            "C_m1",
        )

        # (9) C_{12} = C_{11} + Q_{12}
        mdl.addConstr(C[0, 2] == C[0, 1] + Q[0, 2], "C_m2_first")

        # (10) C_{k2} \geq C_{k-1, 2} + Q_{k2}, \forall k in K/\{1}
        mdl.addConstrs(
            (C[k, 2] >= C[k - 1, 2] + Q[k, 2] for k in K if k > 0),
            "C_m2_seq",
        )

        # (11) C_{k2} - C_{k1} \geq Q_{k2}, \forall k in K
        mdl.addConstrs(
            (C[k, 2] - C[k, 1] >= Q[k, 2] for k in K),
            "flowshop",
        )

        # (12) C_{\text{max}} \geq C_{k2}, \forall k in K
        mdl.addConstr(Cmax >= C[nk - 1, 2], "makespan")

        v = {"X": X, "Z": Z, "P": P, "C": C, "Cmax": Cmax}
        return mdl, v

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[Batch]:
        """Rebuild the schedule by walking positions in order.

        ``Z[b, k]`` tells which batch sits at position ``k``.
        """
        X, Z, P = v["X"], v["Z"], v["P"]
        nb = n_batches or inst.n
        B = range(nb)
        K = range(inst.K)
        order = (next(b for b in B if Z[b, k].X > 0.5) for k in K)
        return self._schedule(
            order,
            lambda b: [j for j in range(inst.n) if X[j, b].X > 0.5],
            lambda b: (P[b, 1].X, P[b, 2].X),
        )


_model = Damodaran2004()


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
    """Build + optimize. Extra Gurobi params via kwargs, e.g. solve(inst, MIPFocus=1)."""
    return _model.solve(inst, n_batches, time_limit, verbose, **params)
