"""MILP model of Matin, Salmasi and Shahvari (2017), Int. J. Prod. Econ. 193, 832-844.

Fm | p-batch, c_i, v_i, s_j, batch composition may differ per machine | Cmax

Equation numbers in the comments refer to Section 2.3 of the paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import gurobipy as gp
from gurobipy import GRB

from ..base import ENDC, FAIL, OKGREEN, Flowshop, Result, _print_table
from ..instances import Instance


@dataclass
class MatinBatch:
    """One batch on ONE machine (composition may differ between machines)."""

    machine: int          # 1..M
    jobs: list[int]
    p: float              # max_j p[machine][j]
    start: float
    c: float


@dataclass
class MatinResult(Result):
    """Result whose ``batches`` is a flat list of per-machine MatinBatch.

    The base ``Result.validate`` assumes 2 machines and one composition shared by
    both, so it cannot validate this model. This override can.
    """

    def validate(self, inst: Instance) -> str:
        EPS = 1e-6
        problems: list[str] = []
        by_m = {m: sorted((b for b in self.batches if b.machine == m),
                          key=lambda b: b.start)
                for m in range(1, inst.M + 1)}
        c_cap = {m: (inst.c[m - 1] if hasattr(inst, "c") else inst.n)
                 for m in range(1, inst.M + 1)}
        done: dict[tuple[int, int], float] = {}

        for m, seq in by_m.items():
            # (a) each job in exactly one non-empty batch on machine m
            seen = [0] * inst.n
            for b in seq:
                if not b.jobs:
                    problems.append(f"M{m}: empty batch")
                for j in b.jobs:
                    if 0 <= j < inst.n:
                        seen[j] += 1
                        done[m, j] = b.c
                    else:
                        problems.append(f"M{m}: unknown job {j}")
            for j, k in enumerate(seen):
                if k != 1:
                    problems.append(f"M{m}: job {j} in {k} batch(es)")

            for idx, b in enumerate(seq):
                # (b) batch time = max job time
                exp = max((inst.p[m][j] for j in b.jobs), default=0)
                if abs(b.p - exp) > EPS:
                    problems.append(f"M{m} batch {idx}: p={b.p:g} != max {exp:g}")
                # (c) size capacity and job-count capacity
                size = sum(inst.s[j] for j in b.jobs)
                if size > inst.S[m - 1] + EPS:
                    problems.append(f"M{m} batch {idx}: size {size:g} > {inst.S[m - 1]:g}")
                if len(b.jobs) > c_cap[m]:
                    problems.append(f"M{m} batch {idx}: {len(b.jobs)} jobs > c={c_cap[m]}")
                # (d) duration consistent
                if abs((b.c - b.start) - b.p) > EPS:
                    problems.append(f"M{m} batch {idx}: duration != p")
                # (e) no overlap on the machine
                if idx > 0 and b.start < seq[idx - 1].c - EPS:
                    problems.append(f"M{m} batch {idx}: overlaps previous batch")
                # (f) flow-shop precedence at job level
                if m > 1:
                    ready = max((done.get((m - 1, j), 0.0) for j in b.jobs),
                                default=0.0)
                    if b.start < ready - EPS:
                        problems.append(f"M{m} batch {idx}: starts before jobs leave M{m - 1}")

        # (g) cmax equals last completion on last machine
        if self.batches:
            last = max((b.c for b in by_m[inst.M]), default=0.0)
            if self.cmax is None or abs(self.cmax - last) > EPS:
                problems.append(f"cmax {self.cmax} != last completion {last:g}")
        elif self.cmax is not None:
            problems.append("cmax reported but no schedule")

        if problems:
            return f"{FAIL}failed{ENDC} ({'; '.join(problems)})"
        return f"{OKGREEN}passed{ENDC}"


class Matin2017(Flowshop):
    """Matin et al. (2017): position-indexed batches, one batch set per machine.

    Instance conventions (same as damodaran_2004):
      inst.n          number of jobs
      inst.M          number of machines (machines are numbered 1..M)
      inst.p[m][j]    processing time of job j on machine m
      inst.s[j]       size of job j
      inst.S[m-1]     size capacity v_i of a batch on machine m
    Additional attribute (new for this model):
      inst.c[m-1]     max number of jobs per batch on machine m
                      (falls back to n, i.e. no count limit, if absent)
    """

    name = "matin_2017"

    def print_schedule(self, batches: list[MatinBatch]) -> None:
        """Print one table per machine (batch sets may differ between machines)."""
        for m in sorted({b.machine for b in batches}):
            rows = sorted((b for b in batches if b.machine == m),
                          key=lambda b: b.start)
            print(f"  M{m}")
            _print_table(rows, "[start,end)")

    def build_model(
        self,
        inst: Instance,
        n_batches: int | None = None,
        env: gp.Env | None = None,
        symmetry_breaking: bool = False,
    ) -> tuple[gp.Model, dict]:
        """Return (model, vars). n_batches is unused: the paper fixes
        B = {1, 2, ..., n}, one batch position per job, and is kept only for a
        common signature.

        symmetry_breaking=True adds a non-paper constraint that pushes empty
        batch positions to the end of each machine's sequence.
        """
        mdl = gp.Model("matin_2017", env=env)
        nb = inst.n  # |B| = n in the paper

        # Sets
        J = range(inst.n)
        B = range(nb)
        V = range(1, inst.M + 1)

        # Parameters
        p, s = inst.p, inst.s
        v = {i: inst.S[i - 1] for i in V}
        c = {i: (inst.c[i - 1] if hasattr(inst, "c") else inst.n) for i in V}
        bigM = sum(p[i][j] for i in V for j in J)

        # Decision variables
        x = mdl.addVars(V, J, B, vtype=GRB.BINARY, name="x")
        pb = mdl.addVars(V, B, lb=0.0, name="pb")
        cb = mdl.addVars(V, B, lb=0.0, name="cb")
        sb = mdl.addVars(V, B, lb=0.0, name="sb")
        cjob = mdl.addVars(V, J, lb=0.0, name="cjob")
        cmax = mdl.addVar(lb=0.0, name="Cmax")

        # (1) Minimize Cmax
        mdl.setObjective(cmax, GRB.MINIMIZE)

        # (2) every job in exactly one batch on every machine
        mdl.addConstrs(
            (gp.quicksum(x[i, j, b] for b in B) == 1 for i in V for j in J),
            "assign",
        )

        # (3) size capacity of each batch
        mdl.addConstrs(
            (gp.quicksum(s[j] * x[i, j, b] for j in J) <= v[i]
             for i in V for b in B),
            "size_cap",
        )

        # (4) max number of jobs per batch
        mdl.addConstrs(
            (gp.quicksum(x[i, j, b] for j in J) <= c[i] for i in V for b in B),
            "count_cap",
        )

        # (5) batch time >= processing time of every job in it
        mdl.addConstrs(
            (pb[i, b] >= p[i][j] * x[i, j, b]
             for i in V for j in J for b in B),
            "batch_time",
        )

        # (6) machine 1 has no idle time: cb_{1b} = sum_{k<=b} pb_{1k}
        mdl.addConstrs(
            (cb[1, b] == gp.quicksum(pb[1, k] for k in range(b + 1)) for b in B),
            "m1_completion",
        )

        # (7) cb_{1b} = cb_{1,b-1} + pb_{1b}, b > first   (implied by (6))
        mdl.addConstrs(
            (cb[1, b] == cb[1, b - 1] + pb[1, b] for b in B if b > 0),
            "m1_recursion",
        )

        # (8) batch completion = start + processing time
        mdl.addConstrs(
            (cb[i, b] == sb[i, b] + pb[i, b] for i in V for b in B),
            "cb_def",
        )

        # (9) first batch on machine 1 starts at 0
        mdl.addConstr(sb[1, 0] == 0, "start0")

        # (10) a batch starts only after all its jobs left the previous machine
        mdl.addConstrs(
            (sb[i, b] >= cjob[i - 1, j] - bigM * (1 - x[i, j, b])
             for i in V if i > 1 for j in J for b in B),
            "release_from_prev",
        )

        # (11) batches on one machine do not overlap
        mdl.addConstrs(
            (sb[i, b] >= cb[i, b - 1] for i in V for b in B if b > 0),
            "no_overlap",
        )

        # (12)-(13) job completion = completion of its batch
        mdl.addConstrs(
            (cjob[i, j] >= cb[i, b] - bigM * (1 - x[i, j, b])
             for i in V for j in J for b in B),
            "cjob_ge_cb",
        )
        mdl.addConstrs(
            (cb[i, b] >= cjob[i, j] - bigM * (1 - x[i, j, b])
             for i in V for j in J for b in B),
            "cb_ge_cjob",
        )

        # (14) consecutive batches on a machine are spaced by at least pb
        mdl.addConstrs(
            (cb[i, b] - cb[i, b - 1] >= pb[i, b]
             for i in V for b in B if b > 0),
            "spacing_batches",
        )

        # (15) consecutive stages of a job are spaced by at least pb
        mdl.addConstrs(
            (cjob[i, j] - cjob[i - 1, j] >= pb[i, b] - bigM * (1 - x[i, j, b])
             for i in V if i > 1 for j in J for b in B),
            "spacing_stages",
        )

        # (16) Cmax >= total batch time on every machine
        mdl.addConstrs(
            (cmax >= gp.quicksum(pb[i, b] for b in B) for i in V),
            "makespan_load",
        )

        # (17) Cmax = completion of the last batch on the last machine
        mdl.addConstr(cmax == cb[inst.M, nb - 1], "makespan")

        # Not in the paper: empty positions go last on each machine.
        if symmetry_breaking:
            mdl.addConstrs(
                (gp.quicksum(x[i, j, b] for j in J)
                 >= gp.quicksum(x[i, j, b + 1] for j in J)
                 for i in V for b in B if b < nb - 1),
                "sym_empty_last",
            )

        vars_ = {"x": x, "pb": pb, "cb": cb, "sb": sb, "cjob": cjob,
                 "Cmax": cmax}
        return mdl, vars_

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[MatinBatch]:
        """Flat list of per-machine batches, ordered by machine then position.

        Only the assignment x and the position order are read from the model.
        Times are recomputed with p = max job time and earliest starts, because
        the MILP only bounds pb from below (a non-critical batch may carry slack
        in pb), and validate() requires p to equal the max exactly.
        """
        x = v["x"]
        nb = inst.n  # |B| = n; n_batches is kept only for a common signature
        out: list[MatinBatch] = []
        done: dict[tuple[int, int], float] = {}
        for i in range(1, inst.M + 1):
            t = 0.0
            for b in range(nb):
                jobs = [j for j in range(inst.n) if x[i, j, b].X > 0.5]
                if not jobs:
                    continue
                p_b = max(inst.p[i][j] for j in jobs)
                ready = max((done[i - 1, j] for j in jobs), default=0.0) if i > 1 else 0.0
                st = max(t, ready)
                t = st + p_b
                for j in jobs:
                    done[i, j] = t
                out.append(MatinBatch(i, jobs, p_b, st, t))
        return out

    def solve(
        self,
        inst: Instance,
        n_batches: int | None = None,
        time_limit: float = 600,
        verbose: bool = False,
        **params,
    ) -> MatinResult:
        """Build, optimize, return a MatinResult (own solve: Result.validate of
        the base class cannot validate m machines / per-machine batches)."""
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", int(verbose))
        env.start()
        mdl, v = self.build_model(inst, n_batches, env)
        mdl.Params.TimeLimit = time_limit
        for k, val in params.items():
            mdl.setParam(k, val)
        mdl.optimize()
        if mdl.SolCount == 0:
            return MatinResult(None, mdl.Status, mdl.Runtime, [])
        batches = self.extract_batches(inst, v, n_batches)
        cmax = max((b.c for b in batches if b.machine == inst.M), default=None)

        return MatinResult(cmax, mdl.Status, mdl.Runtime, batches,
                           print_schedule=self.print_schedule)


_model = Matin2017()


def build_model(
    inst: Instance,
    n_batches: int | None = None,
    env: gp.Env | None = None,
    symmetry_breaking: bool = False,
) -> tuple[gp.Model, dict]:
    return _model.build_model(inst, n_batches, env, symmetry_breaking)


def solve(
    inst: Instance,
    n_batches: int | None = None,
    time_limit: float = 600,
    verbose: bool = False,
    **params,
) -> Result:
    """Build + optimize. Extra Gurobi params via kwargs, e.g. solve(inst, MIPFocus=1)."""
    return _model.solve(inst, n_batches, time_limit, verbose, **params)