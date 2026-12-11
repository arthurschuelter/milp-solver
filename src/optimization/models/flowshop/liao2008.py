"""Improved MILP models of Liao & Liao (2008) for F2 | p-batch, s_j | Cmax."""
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
        print(f"feasible: {self.verify(inst)}\n")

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
        machines = range(inst.M)

        # (a) Every job is assigned to exactly one non-empty batch.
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
            for m in machines:
                pjm = inst.p[m + 1]
                expected = max((pjm[j] for j in batch.jobs), default=0)
                if abs(batch.p[m] - expected) > EPS:
                    problems.append(
                        f"batch {idx}: p_M{m + 1}={batch.p[m]:g} != max_j {expected:g}"
                    )

            # (c) The batch fits on every machine.
            size = sum(inst.s[j] for j in batch.jobs)
            for m in machines:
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
    """Return (model, vars). n_batches defaults to n (one slot per job)."""
    nb = n_batches or inst.n
    J, B = range(inst.n), range(nb)
    p, s = inst.p, inst.s

    B = range(nb)

    mdl = gp.Model(f"liao_2008", env=env)

    # Decision variable X_jb in {0,1}: 1 if job j is in batch b                    (13')
    # Batch index b is also the batch's sequence position (Sec. 2.2, p. 1256).
    X = mdl.addVars(J, B, vtype=GRB.BINARY, name="X")
    # Dependent variable P_bm >= 0: processing time of batch b on machine m        (14')
    P = mdl.addVars(B, M, name="P")


    # C_bm >= 0: completion time of batch b on machine m                           (14')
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
    mdl.addConstrs((gp.quicksum(s[j] * X[j, b] for j in J) <= inst.Smin for b in B), "cap")

    # (4')  P_bm >= p_jm X_jb, for all j, b, m
    #       Batch time is at least that of every job in it, i.e. P_bm = max_{j in b} p_jm
    #       at the optimum (minimisation pushes P_bm down).
    mdl.addConstrs((P[b, m] >= p[m][j] * X[j, b] for j in J for b in B for m in M), "ptime")

    # (5')  C_b1 = sum_{k=1..b} P_k1, for all b
    #       M1 never idles: completion times on M1 are cumulative sums.
    mdl.addConstrs((C[b, 1] == gp.quicksum(P[k, 1] for k in range(b + 1)) for b in B), "C_M1")

    # (6')  C_12 = C_11 + P_12
    #       The first batch starts on M2 as soon as it leaves M1.
    mdl.addConstr(C[0, 2] == C[0, 1] + P[0, 2], "C_M2_first")

    # (10') C_b2 >= C_{b-1,2} + P_b2, for all b in B \ {1}
    #       M2 processes one batch at a time, in sequence.
    mdl.addConstrs((C[b, 2] >= C[b - 1, 2] + P[b, 2] for b in B if b > 0), "C_M2_seq")

    # (11') C_b2 - C_b1 >= P_b2, for all b
    #       Flow precedence: a batch starts on M2 only after it finishes on M1.
    mdl.addConstrs((C[b, 2] - C[b, 1] >= P[b, 2] for b in B), "flow")

    # (12') Cmax >= C_n2
    #       Makespan = completion of the last batch position on M2.
    mdl.addConstr(Cmax >= C[nb - 1, 2], "makespan")

    v = {
        "X": X, 
        "P": P,
        "C": C, 
        "Cmax": Cmax
    }

    return mdl, v


def solve(inst: Instance, n_batches: int | None = None,
          time_limit: float = 600, verbose: bool = False, **params) -> Result:
    """Build + optimize."""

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
        X, P = v["X"], v["P"]
        nb = n_batches or inst.n
        # Rebuild the earliest-start flowshop schedule from the batch order and
        # processing times. The model's C_b2 only lower-bounds completion, so it
        # can carry slack; this gives the actual M1 -> M2 timing.
        batches = []
        m1_free = m2_free = 0.0
        for b in range(nb):
            jobs = [j for j in range(inst.n) if X[j, b].X > 0.5]
            if not jobs:  # skip empty batch slots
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