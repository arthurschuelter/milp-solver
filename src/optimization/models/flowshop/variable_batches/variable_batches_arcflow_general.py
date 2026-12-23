"""M-machine batch flow shop with independent compositions on each machine.

This is the M-machine generalization of ``variable_batches_arcflow.py``.
Each batch position uses Trindade et al.'s capacity graph. Job release
variables link consecutive machines as in Matin et al.'s model with variable
composition. For M = 2 the formulation reduces to the two-machine model.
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


class VariableBatchesArcFlowGeneral(Flowshop):
    """Arc-flow formulation generalized to any number of flow-shop machines.

    Instance conventions (same as matin2017):
      inst.n          number of jobs
      inst.M          number of machines
      inst.p[m][j]    processing time of job j on machine m
      inst.s[j]       size of job j
      inst.S[m-1]     size capacity of a batch on machine m
    Additional optional attribute:
      inst.c[m-1]     max number of jobs per batch on machine m
                      (falls back to no count limit if absent)
    """

    name = "variable_batches_arcflow_general"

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
        max_jobs: Sequence[int | None] | None = None,
    ) -> tuple[gp.Model, dict]:
        """Build the MILP.

        Every machine uses independent batch positions. Release variables
        r_{j,m} link the completion of job j on machine m-1 to the start of
        its batch on machine m for m = 2, ..., M.
        """
        sizes = list(inst.s)
        capacities = tuple(inst.S)
        n = len(sizes)
        machines = len(capacities)
        if machines < 1:
            raise ValueError("give at least one machine")
        if any(m not in inst.p for m in range(1, machines + 1)):
            raise ValueError("inst.p must have one processing-time row per machine")
        times = tuple(
            tuple(map(float, inst.p[m])) for m in range(1, machines + 1)
        )
        if max_jobs is None:
            max_jobs = tuple(inst.c) if hasattr(inst, "c") else (None,) * machines
        else:
            max_jobs = tuple(max_jobs)

        if any(len(row) != n for row in times):
            raise ValueError("sizes and every processing-time row must have the same length")
        if any(not isinstance(size, Integral) or size <= 0 for size in sizes):
            raise ValueError("job sizes must be positive integers")
        if any(
            not isinstance(c, Integral) or c <= 0 for c in capacities
        ):
            raise ValueError("give one positive integer size capacity per machine")
        if n and max(sizes) > min(capacities):
            raise ValueError("each job must fit on every machine")
        if len(max_jobs) != machines or any(
            c is not None and (not isinstance(c, Integral) or c <= 0)
            for c in max_jobs
        ):
            raise ValueError("give one positive job limit or None per machine")
        if any(not isfinite(p) or p < 0 for row in times for p in row):
            raise ValueError("processing times must be finite and nonnegative")

        nb = n_batches or n
        if nb <= 0:
            raise ValueError("n_batches must be positive")

        # horizons[m] = total processing time on machines 1, ..., m.
        # horizons[0] = 0; horizons[M] is the overall singleton-batch horizon.
        horizons = [0.0]
        for processing in times:
            horizons.append(horizons[-1] + sum(processing))
        horizon = horizons[machines]
        if not isfinite(horizon):
            raise ValueError("the sum of processing times must be finite")

        mdl = gp.Model("variable_batches_arcflow_general", env=env)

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
            machine_horizon = horizons[m]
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

        # release[m][j] is the release time of job j onto machine m+2,
        # equivalently its completion time on machine m+1 (0-based source m).
        release = [
            [
                mdl.addVar(
                    lb=sum(times[i][j] for i in range(m + 1)),
                    ub=horizons[m + 1],
                    name=f"r_{j}_{m + 2}",
                )
                for j in jobs
            ]
            for m in range(machines - 1)
        ]
        for m in range(machines - 1):
            source_horizon = horizons[m + 1]
            source_start = starts[m]
            source_duration = durations[m]
            source_x = assignments[m]
            target_start = starts[m + 1]
            target_x = assignments[m + 1]
            release_to_next = release[m]
            for k in positions:
                end = source_start[k] + source_duration[k]
                mdl.addConstr(end <= source_horizon)
                for j in jobs:
                    mdl.addConstr(
                        release_to_next[j] >= end
                        - source_horizon * (1 - source_x[k][j])
                    )
                    mdl.addConstr(
                        target_start[k] >= release_to_next[j]
                        - source_horizon * (1 - target_x[k][j])
                    )

        if n:
            # Active positions form a prefix, so the final position carries the
            # last batch's completion when unused trailing durations are zero.
            mdl.addConstr(Cmax >= starts[-1][-1] + durations[-1][-1])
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
        """Rebuild every machine's schedule with earliest-start timing."""
        ready = [0.0] * inst.n
        batches: list[MatinBatch] = []
        for m in range(inst.M):
            machine_batches = _schedule(
                m + 1, v["x"][m], inst.p[m + 1], ready
            )
            batches.extend(machine_batches)
            ready = [0.0] * inst.n
            for batch in machine_batches:
                for j in batch.jobs:
                    ready[j] = batch.c
        return batches

    def solve(
        self,
        inst: Instance,
        n_batches: int | None = None,
        time_limit: float | None = 600,
        verbose: bool = False,
        max_jobs: Sequence[int | None] | None = None,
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


_model = VariableBatchesArcFlowGeneral()


def build_model(
    inst: Instance,
    n_batches: int | None = None,
    env: gp.Env | None = None,
    max_jobs: Sequence[int | None] | None = None,
) -> tuple[gp.Model, dict]:
    return _model.build_model(inst, n_batches, env, max_jobs)


def solve(
    inst: Instance,
    n_batches: int | None = None,
    time_limit: float | None = 600,
    verbose: bool = False,
    max_jobs: Sequence[int | None] | None = None,
    **params,
) -> MatinResult:
    """Build + optimize. Extra Gurobi params via kwargs."""
    return _model.solve(inst, n_batches, time_limit, verbose, max_jobs, **params)
