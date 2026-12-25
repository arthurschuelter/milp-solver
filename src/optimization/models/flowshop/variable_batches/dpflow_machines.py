"""Aggregate DP-flow for two batch machines with independent compositions.

The time-expanded network selects when each batch runs. A separate DP-flow
per machine counts feasible compositions and uses the first (longest) job
to link each DP path to a batch duration. Individual batches have explicit
size and duration constraints because the DP-flow pools their assignments.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real

import gurobipy as gp
from gurobipy import GRB

from ..base import Flowshop, _print_table
from ..instances import Instance
from .matin2017 import MatinBatch, MatinResult


def _integer(value, label: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be an integer >= {minimum}")  # noqa: TRY004
    if not isinstance(value, Integral) and (not isfinite(value) or value != int(value)):
        raise ValueError(f"{label} must be an integer >= {minimum}")
    if value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


def _instance_data(inst) -> tuple[tuple[int, ...], dict[int, tuple[int, ...]], dict[int, int], int]:
    n = _integer(inst.n, "job count", minimum=0)
    sizes = tuple(_integer(size, "job size") for size in inst.s)
    times = {m: tuple(_integer(p, "processing time") for p in inst.p[m]) for m in (1, 2)}
    if len(sizes) != n or any(len(row) != n for row in times.values()):
        raise ValueError("job sizes and both processing-time rows must have length inst.n")

    raw_capacities = getattr(inst, "S", None)
    if raw_capacities is None:
        raw_capacities = getattr(inst, "capacities", None)
    if raw_capacities is None:
        raw_capacities = (inst.Smin, inst.Smin)
    if isinstance(raw_capacities, Mapping):
        raw_capacities = (raw_capacities[1], raw_capacities[2])
    else:
        raw_capacities = tuple(raw_capacities)
        if len(raw_capacities) == 3:
            raw_capacities = raw_capacities[1:]
    if len(raw_capacities) != 2:
        raise ValueError("give one size capacity per machine")
    capacities = {m: _integer(capacity, "machine capacity")
                  for m, capacity in enumerate(raw_capacities, 1)}
    if max(sizes, default=0) > min(capacities.values()):
        raise ValueError("each job must fit on both machines")

    horizon = getattr(inst, "horizon", None)
    if horizon is not None:
        horizon = _integer(horizon, "horizon", minimum=0)
    else:
        # Processing each job alone in input order gives a feasible horizon.
        completion1 = completion2 = 0
        for p1, p2 in zip(times[1], times[2]):
            completion1 += p1
            completion2 = max(completion1, completion2) + p2
        horizon = completion2
    return sizes, times, capacities, horizon


def _add_temporal_network(mdl, m, sizes, times, capacity, horizon, variables):
    g, x, idle, finish = (variables[key] for key in ("g", "x", "idle", "finish"))
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    arrivals = defaultdict(list)
    starts = defaultdict(list)
    by_job = defaultdict(list)
    by_duration = defaultdict(list)
    row = times[m]
    for t in range(horizon + 1):
        exit_arc = finish[m, t] = mdl.addVar(vtype=GRB.BINARY, name=f"exit_{m}_{t}")
        outgoing[t].append(exit_arc)
        if t < horizon:
            idle_arc = idle[m, t] = mdl.addVar(vtype=GRB.BINARY, name=f"idle_{m}_{t}")
            outgoing[t].append(idle_arc)
            incoming[t + 1].append(idle_arc)

    for d in sorted(set(row)):
        for t in range(horizon - d + 1):
            end = t + d
            # Each job needs enough time for its operation on the other machine.
            eligible = [j for j, p in enumerate(row) if p <= d and
                        (end + times[2][j] <= horizon if m == 1 else times[1][j] <= t)]
            if not any(row[j] == d for j in eligible):
                continue
            use = g[m, t, d] = mdl.addVar(vtype=GRB.BINARY, name=f"g_{m}_{t}_{d}")
            outgoing[t].append(use)
            incoming[end].append(use)
            by_duration[d].append(use)
            for j in eligible:
                assignment = x[m, t, d, j] = mdl.addVar(
                    vtype=GRB.BINARY, name=f"x_{m}_{t}_{d}_{j}"
                )
                mdl.addConstr(assignment <= use)
                by_job[j].append(assignment)
                if m == 1:
                    arrivals[j, end].append(assignment)
                else:
                    starts[j, t].append(assignment)
            mdl.addConstr(
                gp.quicksum(sizes[j] * x[m, t, d, j] for j in eligible)
                <= capacity * use
            )
            mdl.addConstr(
                gp.quicksum(x[m, t, d, j] for j in eligible if row[j] == d) >= use
            )

    for t in range(horizon + 1):
        mdl.addConstr(
            gp.quicksum(outgoing[t]) - gp.quicksum(incoming[t]) == int(t == 0)
        )
    mdl.addConstr(
        gp.quicksum(finish[m, t] for t in range(horizon + 1)) == 1
    )
    for j in range(len(sizes)):
        mdl.addConstr(gp.quicksum(by_job[j]) == 1)
    return by_job, by_duration, arrivals, starts


def _add_dp_flow(mdl, m, sizes, times, capacity, by_job, by_duration, variables):
    f, supply = variables["f"], variables["supply"]
    order = sorted(range(len(sizes)), key=lambda j: (-times[j], j))
    variables["order"][m] = tuple(order)
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    by_job_dp = defaultdict(list)
    by_duration_dp = defaultdict(list)
    sink = (len(order) + 1, 0)

    def arc(tail, head, job=None):
        (i, q), (next_i, next_q) = tail, head
        flow = f[m, tail, head] = mdl.addVar(
            lb=0, ub=len(order),
            name=f"f_{m}_{i}_{q}_{next_i}_{next_q}",
        )
        outgoing[tail].append(flow)
        incoming[head].append(flow)
        if job is not None:
            by_job_dp[job].append(flow)
        return flow

    # Only the positive occupancies of partially filled batches are reachable
    # from earlier layers. Each zero-occupancy state is its own source.
    reachable = set()
    for i, j in enumerate(order):
        size = sizes[j]
        first = supply[m, i] = arc((i, 0), (i + 1, size), j)
        by_duration_dp[times[j]].append(first)
        next_reachable = {size}
        for q in sorted(reachable):
            tail = (i, q)
            arc(tail, (i + 1, q))
            next_reachable.add(q)
            if q + size <= capacity:
                arc(tail, (i + 1, q + size), j)
                next_reachable.add(q + size)
            mdl.addConstr(
                gp.quicksum(incoming[tail]) == gp.quicksum(outgoing[tail])
            )
        reachable = next_reachable
    for q in sorted(reachable):
        tail = (len(order), q)
        mdl.addConstr(
            gp.quicksum(incoming[tail]) == arc(tail, sink)
        )
    mdl.addConstr(
        gp.quicksum(incoming[sink])
        == gp.quicksum(supply[m, i] for i in range(len(order)))
    )
    for duration in sorted(set(times)):
        mdl.addConstr(
            gp.quicksum(by_duration_dp[duration])
            == gp.quicksum(by_duration[duration])
        )
    for j in range(len(sizes)):
        mdl.addConstr(
            gp.quicksum(by_job_dp[j]) == gp.quicksum(by_job[j])
        )


class DpflowMachines(Flowshop):
    """Time-expanded network plus per-machine DP-flow for batch compositions."""

    name = "dpflow_machines"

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
    ) -> tuple[gp.Model, dict]:
        """Build the MILP and return the Gurobi model and variable dictionaries.

        Input follows Trindade's inst.n, inst.s and inst.p[1], inst.p[2].
        Capacities come from inst.S or inst.capacities as a machine-keyed
        mapping or a sequence with two capacities, optionally preceded by
        an unused entry. If both attributes are absent, use inst.Smin in
        both stages. An optional inst.horizon sets a hard makespan bound.
        n_batches is accepted for signature compatibility.
        """
        sizes, times, capacities, horizon = _instance_data(inst)
        mdl = gp.Model("dpflow_machines", env=env)

        variables = {key: {} for key in
                     ("g", "x", "idle", "finish", "f", "supply", "waiting", "order")}
        variables["horizon"] = horizon
        temporal = {}
        for m, capacity in capacities.items():
            temporal[m] = _add_temporal_network(
                mdl, m, sizes, times, capacity, horizon, variables
            )
            by_job, by_duration, _, _ = temporal[m]
            _add_dp_flow(mdl, m, sizes, times[m], min(capacity, sum(sizes)),
                         by_job, by_duration, variables)

        arrivals, starts = temporal[1][2], temporal[2][3]
        waiting = variables["waiting"]
        for j in range(len(sizes)):
            for t in range(horizon):
                waiting[j, t] = mdl.addVar(lb=0, ub=1, name=f"w_{j}_{t}")
            for t in range(horizon + 1):
                mdl.addConstr(
                    waiting.get((j, t - 1), 0)
                    + gp.quicksum(arrivals[j, t])
                    == waiting.get((j, t), 0)
                    + gp.quicksum(starts[j, t])
                )
        mdl.setObjective(
            gp.quicksum(t * variables["finish"][2, t] for t in range(horizon + 1)),
            GRB.MINIMIZE,
        )
        return mdl, variables

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[MatinBatch]:
        """Rebuild both machine schedules from the selected time-network arcs."""
        assignments = defaultdict(list)
        for (m, t, d, j), variable in v["x"].items():
            if variable.X > 0.5:
                assignments[m, t, d].append(j)
        batches: list[MatinBatch] = []
        for (m, t, d), jobs in sorted(assignments.items()):
            batches.append(MatinBatch(
                machine=m,
                jobs=sorted(jobs),
                p=float(d),
                start=float(t),
                c=float(t + d),
            ))
        return batches

    def solve(
        self,
        inst: Instance,
        n_batches: int | None = None,
        time_limit: float | None = 600,
        verbose: bool = False,
        **params,
    ) -> MatinResult:
        """Build, optimize, return a per-machine schedule result.

        Extra keyword arguments are Gurobi parameters, e.g. Threads=1, MIPGap=0.
        The lowercase aliases threads and mip_gap are accepted as well.
        """
        threads = params.pop("threads", None)
        mip_gap = params.pop("mip_gap", None)
        solver_parameters = params.pop("solver_parameters", None)
        if solver_parameters is not None:
            raise ValueError("the Gurobi backend does not accept SCIP solver_parameters")
        if time_limit is not None and (not isfinite(time_limit) or time_limit <= 0):
            raise ValueError("time_limit must be positive, or None for no limit")
        if mip_gap is not None:
            if not isfinite(mip_gap) or mip_gap < 0:
                raise ValueError("mip_gap must be nonnegative and finite")
            params.setdefault("MIPGap", mip_gap)
        if threads is not None:
            params.setdefault("Threads", _integer(threads, "threads"))

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", int(verbose))
        env.start()
        try:
            mdl, v = self.build_model(inst, n_batches, env=env)
            if time_limit is not None:
                mdl.Params.TimeLimit = time_limit
            mdl.Params.MIPGap = 0.0
            for k, val in params.items():
                mdl.setParam(k, val)
            mdl.optimize()

            if mdl.SolCount == 0:
                return MatinResult(None, mdl.Status, mdl.Runtime, [])
            batches = self.extract_batches(inst, v, n_batches)
            last_machine = getattr(inst, "M", 2)
            cmax = max((b.c for b in batches if b.machine == last_machine),
                       default=None)
            return MatinResult(
                cmax, mdl.Status, mdl.Runtime, batches,
                print_schedule=self.print_schedule,
            )
        finally:
            env.dispose()


_model = DpflowMachines()


def build_model(
    inst: Instance,
    n_batches: int | None = None,
    env: gp.Env | None = None,
) -> tuple[gp.Model, dict]:
    return _model.build_model(inst, n_batches, env)


def solve(
    inst: Instance,
    n_batches: int | None = None,
    time_limit: float | None = 600,
    verbose: bool = False,
    **params,
) -> MatinResult:
    """Build + optimize. Extra Gurobi params via kwargs."""
    return _model.solve(inst, n_batches, time_limit, verbose, **params)
