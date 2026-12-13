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
            print(f"{label}  |  ERROR  |  code {self.status}\n")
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
