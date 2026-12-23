"""Two-machine batch flow shop with independent compositions on each machine.

Each batch position uses Trindade et al.'s capacity graph. Job release times
link the machines as in Matin et al.'s model with variable composition.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from math import isfinite
from numbers import Integral

import gurobipy as gp
from gurobipy import GRB

from ..arc_flow import build_graph
from ..base import Flowshop, _print_table
from ..instances import Instance
from .matin2017 import MatinBatch, MatinResult


def _schedule(
    machine: int,
    assignments: Sequence[Sequence],
    processing: Sequence[float],
    ready: Sequence[float],
) -> list[MatinBatch]:
    """Rebuild the earliest-start batches on one machine from its assignments."""
    batches: list[MatinBatch] = []
    end = 0.0
    for assignment in assignments:
        jobs = [j for j, variable in enumerate(assignment) if variable.X > 0.5]
        if not jobs:
            continue
        start = max(end, max(ready[j] for j in jobs))
        p_batch = max(float(processing[j]) for j in jobs)
        end = start + p_batch
        batches.append(MatinBatch(machine, jobs, p_batch, start, end))
    return batches


class VariableBatchesArcFlow(Flowshop):
    """Arc-flow formulations with one batch set per machine.

    Instance conventions (same as matin2017):
      inst.n          number of jobs
      inst.M          number of machines (two)
      inst.p[m][j]    processing time of job j on machine m
      inst.s[j]       size of job j
      inst.S[m-1]     size capacity of a batch on machine m
    Additional optional attribute:
      inst.c[m-1]     max number of jobs per batch on machine m
                      (falls back to no count limit if absent)
    """

    name = "variable_batches_arcflow"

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
        max_jobs: tuple[int | None, int | None] | None = None,
    ) -> tuple[gp.Model, dict]:
        """Build the MILP. Machine 1 and machine 2 use independent batch positions."""
        sizes = list(inst.s)
        p1, p2 = inst.p[1], inst.p[2]
        times = (tuple(map(float, p1)), tuple(map(float, p2)))
        capacities = inst.S
        if max_jobs is None:
            max_jobs = tuple(inst.c) if hasattr(inst, "c") else (None, None)

        n = len(sizes)
        if any(len(row) != n for row in times):
            raise ValueError("sizes, p1, and p2 must have the same length")
        if any(not isinstance(size, Integral) or size <= 0 for size in sizes):
            raise ValueError("job sizes must be positive integers")
        if len(capacities) != 2 or any(
            not isinstance(c, Integral) or c <= 0 for c in capacities
        ):
            raise ValueError("give one positive integer size capacity per machine")
        if n and max(sizes) > min(capacities):
            raise ValueError("each job must fit on both machines")
        if len(max_jobs) != 2 or any(
            c is not None and (not isinstance(c, Integral) or c <= 0)
            for c in max_jobs
        ):
            raise ValueError("give one positive job limit or None per machine")
        if any(not isfinite(p) or p < 0 for row in times for p in row):
            raise ValueError("processing times must be finite and nonnegative")

        nb = n_batches or n
        if nb <= 0:
            raise ValueError("n_batches must be positive")

        horizon1 = sum(times[0])
        horizon = horizon1 + sum(times[1])  # run every job as a singleton
        if not isfinite(horizon):
            raise ValueError("the sum of processing times must be finite")

        mdl = gp.Model("variable_batches_arcflow", env=env)

        jobs = range(n)
        positions = range(nb)
        assignments = []
        starts = []
        durations = []
        active = []
        jobs_by_size = defaultdict(list)
        for j in jobs:
            jobs_by_size[sizes[j]].append(j)
        distinct_sizes = sorted(jobs_by_size)

        for m, (processing, capacity, count_limit) in enumerate(
            zip(times, capacities, max_jobs), 1
        ):
            machine_horizon = horizon1 if m == 1 else horizon
            max_duration = max(processing, default=0.0)
            starts.append([
                mdl.addVar(lb=0, ub=machine_horizon, name=f"s_{m}_{k}")
                for k in positions
            ])
            durations.append([
                mdl.addVar(lb=0, ub=max_duration, name=f"d_{m}_{k}")
                for k in positions
            ])
            active.append([
                mdl.addVar(vtype=GRB.BINARY, name=f"u_{m}_{k}")
                for k in positions
            ])
            assignments.append([
                [mdl.addVar(vtype=GRB.BINARY, name=f"x_{m}_{k}_{j}")
                 for j in jobs]
                for k in positions
            ])
            start, duration, used, x = (
                starts[-1], durations[-1], active[-1], assignments[-1]
            )
            for j in jobs:
                mdl.addConstr(gp.quicksum(x[k][j] for k in positions) == 1)

            # Larger physical capacities have the same feasible paths up to
            # the total size.
            B = min(capacity, sum(sizes))
            job_arcs, loss_origins = build_graph(distinct_sizes, B)
            into = {node: [] for node in range(B + 1)}
            out = {node: [] for node in range(B + 1)}
            arcs_by_size = {size: [] for size in distinct_sizes}
            for tail, head in job_arcs:
                edge = (tail, head)
                into[head].append(edge)
                out[tail].append(edge)
                arcs_by_size[head - tail].append(edge)

            for k in positions:
                # Assignment counts are integer. A unit flow enforces capacity
                # even if it splits, since each of its source-to-sink paths fits.
                flow = {
                    edge: mdl.addVar(lb=0, ub=1, name=f"f_{m}_{k}_{edge[0]}_{edge[1]}")
                    for edge in job_arcs
                }
                loss = {
                    node: mdl.addVar(lb=0, ub=1, name=f"y_{m}_{k}_{node}")
                    for node in loss_origins
                }
                mdl.addConstr(gp.quicksum(flow[edge] for edge in out[0]) == used[k])
                for node in loss_origins:
                    mdl.addConstr(
                        gp.quicksum(flow[edge] for edge in into[node])
                        == gp.quicksum(flow[edge] for edge in out[node]) + loss[node]
                    )
                mdl.addConstr(
                    gp.quicksum(flow[edge] for edge in into[B])
                    + gp.quicksum(loss.values())
                    == used[k]
                )
                for size, matching in jobs_by_size.items():
                    mdl.addConstr(
                        gp.quicksum(x[k][j] for j in matching)
                        == gp.quicksum(flow[edge] for edge in arcs_by_size[size])
                    )

                if count_limit is not None:
                    mdl.addConstr(
                        gp.quicksum(x[k][j] for j in jobs)
                        <= count_limit * used[k]
                    )
                mdl.addConstr(duration[k] <= max_duration * used[k])
                for j in jobs:
                    mdl.addConstr(x[k][j] <= used[k])
                    mdl.addConstr(duration[k] >= processing[j] * x[k][j])

                if k:
                    mdl.addConstr(used[k] <= used[k - 1])
                    previous_end = start[k - 1] + duration[k - 1]
                    if m == 1:
                        mdl.addConstr(start[k] == previous_end)
                    else:
                        mdl.addConstr(start[k] >= previous_end)
                elif m == 1:
                    mdl.addConstr(start[k] == 0)

        Cmax = mdl.addVar(lb=0, ub=horizon, name="Cmax")
        # With no idle time on machine 1, the sum of its job times is a valid
        # big M.
        release = [
            mdl.addVar(lb=times[0][j], ub=horizon1, name=f"r_{j}")
            for j in jobs
        ]
        for k in positions:
            end1 = starts[0][k] + durations[0][k]
            mdl.addConstr(end1 <= horizon1)
            for j in jobs:
                mdl.addConstr(
                    release[j] >= end1 - horizon1 * (1 - assignments[0][k][j])
                )
                mdl.addConstr(
                    starts[1][k] >= release[j]
                    - horizon1 * (1 - assignments[1][k][j])
                )
        if n:
            # Active positions form a prefix, so the final position carries the
            # last M2 batch's completion when unused trailing durations are zero.
            mdl.addConstr(Cmax >= starts[1][-1] + durations[1][-1])
        mdl.setObjective(Cmax, GRB.MINIMIZE)

        variables = {
            "x": assignments,
            "u": active,
            "start": starts,
            "duration": durations,
            "release": release,
            "Cmax": Cmax,
        }
        return mdl, variables

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[MatinBatch]:
        """Rebuild both machine schedules with earliest-start timing."""
        ready = [0.0] * inst.n
        machine1 = _schedule(1, v["x"][0], inst.p[1], ready)
        for batch in machine1:
            for j in batch.jobs:
                ready[j] = batch.c
        machine2 = _schedule(2, v["x"][1], inst.p[2], ready)
        return machine1 + machine2

    def solve(
        self,
        inst: Instance,
        n_batches: int | None = None,
        time_limit: float | None = 600,
        verbose: bool = False,
        max_jobs: tuple[int | None, int | None] | None = None,
        **params,
    ) -> MatinResult:
        """Build, optimize, return a per-machine schedule result."""
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", int(verbose))
        env.start()
        try:
            mdl, v = self.build_model(inst, n_batches, env=env, max_jobs=max_jobs)
            if time_limit is not None:
                mdl.Params.TimeLimit = time_limit
            mdl.Params.MIPGap = 0.0
            for k, val in params.items():
                mdl.setParam(k, val)
            mdl.optimize()

            if mdl.SolCount == 0:
                return MatinResult(None, mdl.Status, mdl.Runtime, [])
            batches = self.extract_batches(inst, v, n_batches)
            cmax = max((b.c for b in batches if b.machine == inst.M), default=None)
            return MatinResult(
                cmax, mdl.Status, mdl.Runtime, batches,
                print_schedule=self.print_schedule,
            )
        finally:
            env.dispose()


_model = VariableBatchesArcFlow()


def build_model(
    inst: Instance,
    n_batches: int | None = None,
    env: gp.Env | None = None,
    max_jobs: tuple[int | None, int | None] | None = None,
) -> tuple[gp.Model, dict]:
    return _model.build_model(inst, n_batches, env, max_jobs)


def solve(
    inst: Instance,
    n_batches: int | None = None,
    time_limit: float | None = 600,
    verbose: bool = False,
    max_jobs: tuple[int | None, int | None] | None = None,
    **params,
) -> MatinResult:
    """Build + optimize. Extra Gurobi params via kwargs."""
    return _model.solve(inst, n_batches, time_limit, verbose, max_jobs, **params)
