"""Shared machinery for the two-machine flow-shop batching models.

Concrete formulations (Liao & Liao 2008, Damodaran & Srihari 2004) subclass
:class:`Flowshop` and only provide their model plus the batch extraction.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import gurobipy as gp
from gurobipy import GRB

from .instances import Instance

M = (1, 2)

OKGREEN = "\033[92m"
FAIL = "\033[91m"
WARN = "\033[93m"
ENDC = "\033[0m"

_STATUS_NAMES = {
    GRB.SUBOPTIMAL: "suboptimal",
    GRB.INFEASIBLE: "infeasible",
    GRB.INF_OR_UNBD: "infeasible or unbounded",
    GRB.UNBOUNDED: "unbounded",
    GRB.TIME_LIMIT: "time limit",
    GRB.INTERRUPTED: "interrupted",
}
_FAILED_STATUSES = (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED)


def _fmt_jobs(jobs: list[int]) -> str:
    return "{" + ",".join(str(j) for j in jobs) + "}"


def _fmt_window(start: float, end: float) -> str:
    return f"[{start:g},{end:g})"


def _print_table(rows: Iterable, head: str) -> None:
    """Print one ``#/jobs/[start,end)`` table for a list of batches."""
    print(f"  {'#':>2}  {'jobs':<16} {head:>16} ")
    print(f"  {'-' * 2}  {'-' * 16} {'-' * 16} ")
    for k, b in enumerate(rows, 1):
        print(f"  {k:>2}  {_fmt_jobs(b.jobs):<16} "
              f"{_fmt_window(b.start, b.c):>16} ")


def print_schedule(batches: Iterable[Batch]) -> None:
    """Print the batch table for a one-machine or two-machine schedule."""
    batches = list(batches)
    if not batches:
        return
    if not isinstance(batches[0].c, tuple):
        _print_table(batches, "[start,end)")
        return

    heads = ("M1 [start,end)", "M2 [start,end)")
    print(f"  {'#':>2}  {'jobs':<16}" + "".join(f" {h:>16} " for h in heads))
    print(f"  {'-' * 2}  {'-' * 16}" + "".join(f" {'-' * 16} " for _ in heads))
    for k, b in enumerate(batches, 1):
        spans = zip(b.start, b.c)
        windows = "".join(f" {_fmt_window(s, e):>16} " for s, e in spans)
        print(f"  {k:>2}  {_fmt_jobs(b.jobs):<16}{windows}")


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
    # Printer of the model that produced this result. Overridden by models whose
    # schedule does not fit the standard one/two-machine table (e.g. Matin 2017).
    print_schedule: Callable[[list[Batch]], None] | None = field(
        default=None, repr=False, compare=False
    )

    def printResults(
        self,
        inst: Instance,
        modelName: str,
        printSchedule: Callable[[list[Batch]], None] | None = None,
    ) -> None:
        """Print one summary + schedule block per (model, instance) result."""
        print()
        label = f"{modelName}/{inst.name}"

        if self.status != GRB.OPTIMAL:
            name = _STATUS_NAMES.get(self.status, f"status code {self.status}")
            color = FAIL if self.status in _FAILED_STATUSES else WARN
            print(f"{label}  |  ERROR  |  {self.runtime:.2f}s")
            print(f"status: {color}{name}{ENDC}\n")
            return

        cmax = f"{self.cmax:g}" if self.cmax is not None else "—"
        line = f"{label}  |  Cmax={cmax}  |  {self.runtime:.2f}s"
        print(line)

        if not self.batches:
            print("  (no feasible schedule)\n")
            return

        printer = self.print_schedule or printSchedule
        if printer is not None:
            printer(self.batches)
        print(f"validation: {self.validate(inst)}\n")

    def validate(self, inst: Instance, tol: float = 1e-4) -> str:
        """Check, independently of the MILP, that the schedule is feasible.

        Assumes ``self.batches`` is in processing order (permutation flow shop).
        Checks: (a) jobs partition into non-empty batches; (b) batch p is the
        max over its jobs; (c) batches fit each machine; (d) reported times are
        non-negative, non-overlapping and respect M1 -> M2 precedence;
        (e) cmax equals both the last M2 completion and the makespan of the
        earliest-start schedule rebuilt from the job sequence alone.
        """
        problems: list[str] = []

        def verdict() -> str:
            if problems:
                return f"{FAIL}failed{ENDC} ({'; '.join(problems)})"
            return f"{OKGREEN}passed{ENDC}"

        if inst.M != 2:
            problems.append(f"expected 2 machines, got {inst.M}")
            return verdict()

        # (a) Every job is in exactly one non-empty batch.
        seen = [0] * inst.n
        for idx, batch in enumerate(self.batches):
            if not batch.jobs:
                problems.append(f"batch {idx}: empty")
            for j in batch.jobs:
                if 0 <= j < inst.n:
                    seen[j] += 1
                else:
                    problems.append(f"batch {idx}: unknown job {j}")
        problems += [f"job {j} in {c} batch(es)"
                     for j, c in enumerate(seen) if c != 1]
        if problems:  # later checks index by job id, so stop here
            return verdict()

        ref_m1 = ref_m2 = 0.0   # earliest-start schedule rebuilt from jobs only
        prev_c = (0.0, 0.0)     # reported completions of the previous batch
        for idx, batch in enumerate(self.batches):
            # (b) Processing time is the max over the batch's jobs.
            ref_p = tuple(max(inst.p[m + 1][j] for j in batch.jobs)
                          for m in range(2))
            for m in range(2):
                if abs(batch.p[m] - ref_p[m]) > tol:
                    problems.append(
                        f"batch {idx}: p_M{m + 1}={batch.p[m]:g} != max_j {ref_p[m]:g}"
                    )

            # (c) The batch fits on both machines.
            size = sum(inst.s[j] for j in batch.jobs)
            for m in range(2):
                if size > inst.S[m] + tol:
                    problems.append(
                        f"batch {idx}: size {size:g} > S_M{m + 1}={inst.S[m]:g}"
                    )

            # (d) Reported times: start >= 0, no overlap, M2 after M1.
            start1, start2 = batch.start
            end1, _ = batch.c
            if min(start1, start2) < -tol:
                problems.append(f"batch {idx}: starts before time 0")
            if start1 < prev_c[0] - tol:
                problems.append(f"batch {idx}: overlaps previous batch on M1")
            if start2 < prev_c[1] - tol:
                problems.append(f"batch {idx}: overlaps previous batch on M2")
            if start2 < end1 - tol:
                problems.append(f"batch {idx}: starts on M2 before finishing M1")
            prev_c = batch.c

            # Reference schedule from the job sequence alone.
            ref_m1 += ref_p[0]
            ref_m2 = max(ref_m1, ref_m2) + ref_p[1]

        # (e) cmax matches the reported and the recomputed makespan.
        if self.cmax is None:
            problems.append("cmax missing")
        else:
            last = max(b.c[1] for b in self.batches)
            if abs(self.cmax - last) > tol:
                problems.append(f"cmax {self.cmax:g} != last M2 completion {last:g}")
            if abs(self.cmax - ref_m2) > tol:
                problems.append(f"cmax {self.cmax:g} != recomputed makespan {ref_m2:g}")

        return verdict()


class Flowshop:
    """Base class for two-machine flow-shop batch scheduling MILPs.

    Subclasses implement :meth:`build_model` and :meth:`extract_batches`;
    the solve/optimize/dispose lifecycle is shared here.
    """

    name: str = "flowshop"

    def print_schedule(self, batches: list[Batch]) -> None:
        """Print the standard one/two-machine batch table."""
        print_schedule(batches)

    def build_model(
        self,
        inst: Instance,
        n_batches: int | None = None,
        env: gp.Env | None = None,
    ) -> tuple[gp.Model, dict]:
        raise NotImplementedError

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[Batch]:
        raise NotImplementedError

    @staticmethod
    def _schedule(
        order: Iterable[int],
        jobs_of: Callable[[int], list[int]],
        p_of: Callable[[int], tuple[float, float]],
    ) -> list[Batch]:
        """Rebuild the earliest-start schedule by walking batches in sequence.

        ``order`` yields the batch identifiers in processing order; ``jobs_of``
        and ``p_of`` map a batch identifier to its jobs and its M1/M2 processing
        times. Empty batches are skipped.
        """
        batches: list[Batch] = []
        m1_free = m2_free = 0.0
        for b in order:
            jobs = jobs_of(b)
            if not jobs:
                continue
            p1, p2 = p_of(b)
            end1 = m1_free + p1
            start2 = max(end1, m2_free)
            end2 = start2 + p2
            batches.append(Batch(jobs=jobs, p=(p1, p2), c=(end1, end2)))
            m1_free, m2_free = end1, end2
        return batches

    def solve(
        self,
        inst: Instance,
        n_batches: int | None = None,
        time_limit: float = 600,
        verbose: bool = False,
        **params,
    ) -> Result:
        """Build + optimize, returning a :class:`Result`."""
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", int(verbose))
        env.start()
        try:
            mdl, v = self.build_model(inst, n_batches, env=env)
            mdl.Params.TimeLimit = time_limit
            for k, val in params.items():
                mdl.setParam(k, val)
            mdl.optimize()

            if mdl.SolCount == 0:
                return Result(None, mdl.Status, mdl.Runtime)
            batches = self.extract_batches(inst, v, n_batches)
            return Result(mdl.ObjVal, mdl.Status, mdl.Runtime, batches,
                          print_schedule=self.print_schedule)
        finally:
            env.dispose()
