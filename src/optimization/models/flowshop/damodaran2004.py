"""MILP models of Damodaran and Srihari (2004) for F2 | p-batch, s_j | Cmax."""
from __future__ import annotations

from dataclasses import dataclass, field
import string

import gurobipy as gp
from gurobipy import GRB

from .instances import Instance

M = (1, 2)

@dataclass
class Batch:
    """One batch's jobs and its schedule on the two machines (M1, M2)."""
    jobs: list[int]
    p: tuple[float, float]  # processing time on M1, M2
    c: tuple[float, float]  # completion time on M1, M2

    @property
    def start(self) -> tuple[float, float]:
        return (self.c[0] - self.p[0], self.c[1] - self.p[1])


@dataclass
class Result:
    cmax: float | None
    status: int
    runtime: float
    batches: list[Batch] = field(default_factory=list)

    def printResults(self, inst: Instance, modelName: string, printSchedule) -> None:
        """Print one summary + schedule block per (model, instance) result."""
        print()
        label = f"{modelName}/{inst.name}"

        if self.status != GRB.OPTIMAL:
            print(f"{label}  |  ERROR  |  code {self.status}\n")
            return

        cmax = f"{self.cmax:g}" if self.cmax is not None else "—"
        line = f"{label}  |  Cmax={cmax}  |  {self.runtime:.2f}s"
        print(line)

        if not self.batches:
            print("  (no feasible schedule)\n")
            return

        printSchedule(self.batches)
        print(f"feasibility: {self.verify(inst)}\n")

    def verify(self, inst: Instance) -> str:
        """Check that the returned schedule is feasible for the instance.

        Verifies, independently of the MILP, that:
          * every job is processed in exactly one batch (and no batch is empty);
          * every batch fits on each machine (``sum_j s_j <= S_m``);
          * each batch's processing time equals the maximum over its jobs;
          * the batches do not overlap on either machine and M2 never starts a
            batch before it finishes on M1 (flow-shop precedence);
          * the reported ``cmax`` equals the last completion time on M2.
        """
        OKGREEN = '\033[92m'
        FAIL = '\033[91m'
        ENDC = '\033[0m'
        EPS = 1e-6
        problems: list[str] = []

        # Every job is assigned to exactly one non-empty batch.
        seen = [0] * inst.n
        for batch in self.batches:
            if not batch.jobs:
                problems.append("empty batch")
            for j in batch.jobs:
                if not 0 <= j < inst.n:
                    problems.append(f"unknown job {j}")
                else:
                    seen[j] += 1
        for j, count in enumerate(seen):
            if count != 1:
                problems.append(f"job {j} in {count} batch(es)")

        for idx, batch in enumerate(self.batches):
            # (b) The batch's processing time is the maximum over its jobs.
            for m in range(inst.M):
                pjm = inst.p[m + 1]
                expected = max((pjm[j] for j in batch.jobs), default=0)
                if abs(batch.p[m] - expected) > EPS:
                    problems.append(
                        f"batch {idx}: p_M{m + 1}={batch.p[m]:g} != max_j {expected:g}"
                    )

            # (c) The batch fits on every machine.
            size = sum(inst.s[j] for j in batch.jobs)
            for m in range(inst.M):
                if size > inst.S[m] + EPS:
                    problems.append(
                        f"batch {idx}: size {size:g} > S_M{m + 1}={inst.S[m]:g}"
                    )

            # (d) Recorded timing is consistent with the processing times.
            start1, start2 = batch.start
            end1, end2 = batch.c
            if abs((end1 - start1) - batch.p[0]) > EPS:
                problems.append(f"batch {idx}: M1 duration != p_M1")
            if abs((end2 - start2) - batch.p[1]) > EPS:
                problems.append(f"batch {idx}: M2 duration != p_M2")

            # (e) Machines are single-threaded and M2 respects M1 completion.
            prev = self.batches[idx - 1] if idx > 0 else None
            if prev is not None and start1 < prev.c[0] - EPS:
                problems.append(f"batch {idx}: overlaps previous batch on M1")
            if prev is not None and start2 < prev.c[1] - EPS:
                problems.append(f"batch {idx}: overlaps previous batch on M2")
            if start2 < end1 - EPS:
                problems.append(f"batch {idx}: starts on M2 before finishing M1")

        # (f) cmax matches the completion of the last batch on M2.
        if self.batches:
            computed_cmax = max(batch.c[1] for batch in self.batches)
            if self.cmax is None or abs(self.cmax - computed_cmax) > EPS:
                problems.append(
                    f"cmax {self.cmax} != last M2 completion {computed_cmax:g}"
                )
        elif self.cmax is not None:
            problems.append("cmax reported but no schedule")

        if problems:
            return f"{FAIL}infeasible{ENDC} ({'; '.join(problems)})"
        return f"{OKGREEN}feasible{ENDC}"


def build_model(inst: Instance, n_batches: int | None = None,
                env: gp.Env | None = None) -> tuple[gp.Model, dict]:
    """ 
        Model 2-FS.
        Return (model, vars). n_batches defaults to n (one slot per job).
    """

    mdl = gp.Model(f"damodaran_2004", env=env)
    nb = n_batches or inst.n
    nk = inst.K
    
    # Sets
    J = range(inst.n)
    B = range(nb)
    M = range(1, inst.M+1)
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
    D = mdl.addVars(K, M, name="D")
    Q = mdl.addVars(K, M, name="Q")

    # Constraints
    # (1) Minimize C_{max}
    mdl.setObjective(Cmax, GRB.MINIMIZE)

    # (2) \sum_{b \in B} X_{jb} = 1, \forall j \in J
    mdl.addConstrs(
        # (X.sum(j, "*") == 1 for j in J), 
        (gp.quicksum(X[j, b] for b in B) == 1 for j in J),
        "assign"
    )

    # (3) \sum_{j \in J} s_jX_{jb} \leq S_m, \forall b \in B, m \in M
    mdl.addConstrs(
        (gp.quicksum(s[j] * X[j, b] for j in J) <= inst.S[m-1] for b in B for m in M), 
        "capacity"
    )

    # (4) P_{bm} \geq p_{jm}X_{jb}
    mdl.addConstrs(
        (P[b, m] >= p[m][j] * X[j, b] for j in J for b in B for m in M),
        "p_time"
    )

    # (5) \sum_{k \in K} Z_{bk} = 1
    mdl.addConstrs(
        (gp.quicksum(Z[b, k] for k in K) == 1 for b in B),
        "z_position_batch"
    )

    # (6) \sum_{b \in B} Z_{bk} = 1
    mdl.addConstrs(
        (gp.quicksum(Z[b, k] for b in B) == 1 for k in K),
        "z_batch_position"
    )

    # (7) Q_{km} \geq P_{bm} + BigM(Z_{bk}-1), \forall b in B, k in K, m in M
    bigM = {m: max(p[m][j] for j in J) for m in M}
    mdl.addConstrs(
        (Q[k, m] >= P[b, m] - bigM[m] * (1 - Z[b, k])
        for b in B for k in K for m in M),
        "q_link",
    )

    # (8) C_{k1} = \sum_{k'=1}^{k}{Q_{k'1}}, \forall k in K
    # mdl.addConstrs(
    #     (C[k, 1] == gp.quicksum(Q[kp, 1] for kp in range(k + 1)) for k in K),
    #     "C_m1"
    # )
    mdl.addConstr(C[0, 1] == Q[0, 1], "C_m1_first")
    mdl.addConstrs(
        (C[k, 1] == C[k - 1, 1] + Q[k, 1] for k in K if k > 0),
        "C_m1",
    )

    # (9) C_{12} = C_{11} + Q_{12}
    mdl.addConstr(
        (C[0, 2] == C[0, 1] + Q[0, 2]),
        "C_m2_first"
    )

    # (10) C_{k2} \geq C_{k-1, 2} + Q_{k2}, \forall k in K/\{1\} 
    mdl.addConstrs(
        (C[k, 2] >= C[k-1, 2] + Q[k, 2] for k in K if k > 0),
        "C_m2_seq"
    )

    # (11) C_{k2} - C_{k1} \geq Q_{k2}, \forall k in K
    mdl.addConstrs(
        (C[k, 2] - C[k, 1] >= Q[k, 2] for k in K),
        "flowshop"
    )

    # (12) C_{\text{max}} \geq C_{k2}, \forall k in K
    mdl.addConstr(
        Cmax >= C[nk - 1, 2],
        "makespan"
    )

    v = {
        "X": X, 
        "Z": Z,
        "P": P,
        "C": C,
        "Cmax": Cmax
    }

    return mdl, v

def solve(inst: Instance, n_batches: int | None = None,
          time_limit: float = 600, verbose: bool = False, **params) -> Result:
    """Build + optimize. Extra Gurobi params via kwargs, e.g. solve(inst, MIPFocus=1)."""

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", int(verbose))
    env.start()

    try:
        mdl, v = build_model(inst, n_batches, env=env)
        mdl.Params.TimeLimit = time_limit
        for k, val in params.items():
            mdl.setParam(k, val)
        mdl.optimize()

        if mdl.SolCount == 0:
            return Result(None, mdl.Status, mdl.Runtime)
        X, Z, P = v["X"], v["Z"], v["P"]
        nb = n_batches or inst.n
        B = range(nb)
        K = range(inst.K)
        # Rebuild the earliest-start flowshop schedule by walking the positions
        # in order (Z[b, k] tells which batch sits at position k).
        batches = []
        m1_free = m2_free = 0.0
        for k in K:
            b = next(b for b in B if Z[b, k].X > 0.5)
            jobs = [j for j in range(inst.n) if X[j, b].X > 0.5]
            if not jobs:  # empty batch at this position
                continue
            p1, p2 = P[b, 1].X, P[b, 2].X
            end1 = m1_free + p1
            start2 = max(end1, m2_free)
            end2 = start2 + p2
            batches.append(Batch(jobs=jobs, p=(p1, p2), c=(end1, end2)))
            m1_free, m2_free = end1, end2
        return Result(mdl.ObjVal, mdl.Status, mdl.Runtime, batches)

    finally:
        env.dispose()
