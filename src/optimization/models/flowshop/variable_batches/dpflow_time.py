"""Time-indexed DP-flow MILP for two machines with independent batch composition.

The packing DAG topology is shared by all starts of a machine. Each start has
its own continuous flow and links its batch assignments by job identity.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

import gurobipy as gp
from gurobipy import GRB

from ..base import Flowshop, _print_table
from ..instances import Instance
from .matin2017 import MatinBatch, MatinResult


def _integer(value, name: str, minimum: int = 1) -> int:
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be an integer >= {minimum}") from error
    if isinstance(value, bool) or integer != value or integer < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return integer


def _machine_pair(value, name: str) -> tuple:
    try:
        if isinstance(value, Mapping):
            return value[1], value[2]
        capacities = tuple(value)
        first, second = capacities[1:] if len(capacities) == 3 else capacities
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must provide a value for each of machines 1 and 2") from error
    return first, second


def _instance_data(inst):
    n = _integer(inst.n, "inst.n", minimum=0)
    sizes = tuple(_integer(size, "job size") for size in inst.s)
    times = {m: tuple(_integer(p, "processing time") for p in inst.p[m]) for m in (1, 2)}
    if len(sizes) != n or any(len(row) != n for row in times.values()):
        raise ValueError("inst.s, inst.p[1], and inst.p[2] must have length inst.n")

    capacities = getattr(inst, "S", None)
    if capacities is None:
        capacities = getattr(inst, "capacities", None)
    if capacities is None:
        capacities = (inst.Smin, inst.Smin)
    capacities = {m: _integer(capacity, "machine capacity")
                  for m, capacity in enumerate(_machine_pair(capacities, "size capacities"), 1)}
    if sizes and max(sizes) > min(capacities.values()):
        raise ValueError("each job must fit on both machines")

    horizon = getattr(inst, "horizon", None)
    if horizon is None:
        # Running singleton batches in input order on both machines is feasible.
        end1 = end2 = 0
        for p1, p2 in zip(times[1], times[2]):
            end1 += p1
            end2 = max(end1, end2) + p2
        horizon = end2
    else:
        horizon = _integer(horizon, "inst.horizon", minimum=0)
    return sizes, times, capacities, horizon


_State = tuple[int, int]
_Arc = tuple[_State, _State]


@dataclass(frozen=True)
class _PackingGraph:
    order: list[int]
    arcs: list[_Arc]
    incoming: dict[_State, list[_Arc]]
    outgoing: dict[_State, list[_Arc]]
    take: dict[int, list[_Arc]]
    sink: _State


def _packing_graph(sizes, processing, capacity: int) -> _PackingGraph:
    """Build reachable occupancies ordered by decreasing processing time."""
    order = sorted(range(len(sizes)), key=processing.__getitem__, reverse=True)
    arcs = []
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    take = defaultdict(list)

    def add(tail: _State, head: _State, job: int | None = None) -> None:
        arc = (tail, head)
        arcs.append(arc)
        incoming[head].append(arc)
        outgoing[tail].append(arc)
        if job is not None:
            take[job].append(arc)

    occupied = set()
    for i, j in enumerate(order):
        size = sizes[j]
        # Source (i, 0) has exactly one outgoing arc, inserting its own job.
        add((i, 0), (i + 1, size), j)
        updated = occupied | {size}
        for q in sorted(occupied):
            add((i, q), (i + 1, q))
            if q + size <= capacity:
                add((i, q), (i + 1, q + size), j)
                updated.add(q + size)
        occupied = updated

    sink = (len(order), -1)
    for q in sorted(occupied):
        add((len(order), q), sink)
    return _PackingGraph(order, arcs, incoming, outgoing, take, sink)


def _temporal_path(mdl, m, times, horizon):
    """Choose a single source-to-finish path in the machine's time graph."""
    processing = times[m]
    durations = sorted(set(processing))
    earliest = (0,) * len(processing) if m == 1 else times[1]
    latest = tuple(horizon - p for p in times[2]) if m == 1 else (horizon,) * len(processing)
    assigned_jobs = {}
    for d in durations:
        for t in range(horizon - d + 1):
            # Each task has to fit the duration and have time for its other stage.
            eligible = [j for j, p in enumerate(processing)
                        if p <= d and earliest[j] <= t and t + d <= latest[j]]
            if any(processing[j] == d for j in eligible):
                assigned_jobs[t, d] = eligible

    g = {(m, t, d): mdl.addVar(vtype=GRB.BINARY, name=f"g_{m}_{t}_{d}")
         for t, d in assigned_jobs}
    idle = {(m, t): mdl.addVar(vtype=GRB.BINARY, name=f"idle_{m}_{t}")
            for t in range(horizon)}
    finish = {(m, t): mdl.addVar(vtype=GRB.BINARY, name=f"finish_{m}_{t}")
              for t in range(horizon + 1)}
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for (_, t, d), var in g.items():
        outgoing[t].append(var)
        incoming[t + d].append(var)
    for (_, t), var in idle.items():
        outgoing[t].append(var)
        incoming[t + 1].append(var)
    for t in range(horizon + 1):
        mdl.addConstr(
            gp.quicksum(outgoing[t]) + finish[m, t] - gp.quicksum(incoming[t])
            == int(t == 0)
        )

    x = {}
    for (t, d), eligible in assigned_jobs.items():
        for j in eligible:
            x[m, t, d, j] = mdl.addVar(vtype=GRB.BINARY, name=f"x_{m}_{t}_{d}_{j}")
            mdl.addConstr(x[m, t, d, j] <= g[m, t, d])
    return g, idle, finish, x


def _packing_flows(mdl, m, sizes, processing, capacity, g, x):
    """Link each start's independent packing flow to its temporal choices."""
    graph = _packing_graph(sizes, processing, capacity)
    sources_by_duration = defaultdict(list)
    for i, j in enumerate(graph.order):
        sources_by_duration[processing[j]].append(i)
    batches_by_start = defaultdict(dict)
    for (_, t, d), var in g.items():
        batches_by_start[t][d] = var
    assigned_by_start_job = defaultdict(list)
    for (_, t, _, j), var in x.items():
        assigned_by_start_job[t, j].append(var)
    intermediate = sorted((graph.incoming.keys() | graph.outgoing.keys()) -
                          {graph.sink} - {(i, 0) for i in range(len(graph.order))})

    f, supply = {}, {}
    for t, batches in sorted(batches_by_start.items()):
        # In an integer schedule only one positive-duration batch starts here.
        flow = {arc: mdl.addVar(lb=0, ub=1, name=f"f_{m}_{t}_{i}")
                for i, arc in enumerate(graph.arcs)}
        for (tail, head), var in flow.items():
            f[m, t, tail, head] = var
        for i in range(len(graph.order)):
            first_arc, = graph.outgoing[i, 0]
            supply[m, t, i] = flow[first_arc]
        for d, sources in sorted(sources_by_duration.items()):
            mdl.addConstr(
                gp.quicksum(supply[m, t, i] for i in sources)
                == batches.get(d, 0)
            )
        for state in intermediate:
            mdl.addConstr(
                gp.quicksum(flow[arc] for arc in graph.incoming[state])
                == gp.quicksum(flow[arc] for arc in graph.outgoing[state])
            )
        mdl.addConstr(
            gp.quicksum(flow[arc] for arc in graph.incoming[graph.sink])
            == gp.quicksum(batches.values())
        )
        # Binary job assignments identify one common subset on every positive
        # path. Its DP path enforces physical capacity and the first duration.
        for j in range(len(sizes)):
            mdl.addConstr(
                gp.quicksum(flow[arc] for arc in graph.take[j])
                == gp.quicksum(assigned_by_start_job[t, j])
            )
    return f, supply


def _waiting_flow(mdl, n: int, horizon: int, x):
    arrivals, departures = defaultdict(list), defaultdict(list)
    coverage = defaultdict(list)
    for (m, t, d, j), var in x.items():
        coverage[m, j].append(var)
        if m == 1:
            arrivals[j, t + d].append(var)
        else:
            departures[j, t].append(var)
    waiting = {(j, t): mdl.addVar(lb=0, ub=1, name=f"wait_{j}_{t}")
               for j in range(n) for t in range(horizon)}
    for j in range(n):
        for m in (1, 2):
            mdl.addConstr(gp.quicksum(coverage[m, j]) == 1)
        for t in range(horizon + 1):
            mdl.addConstr(
                waiting.get((j, t - 1), 0) + gp.quicksum(arrivals[j, t])
                == gp.quicksum(departures[j, t]) + waiting.get((j, t), 0)
            )
    return waiting


class DpflowTime(Flowshop):
    """Time-indexed network plus per-start packing DP-flow formulations."""

    name = "dpflow_time"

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
        """Build the start-indexed MILP with the same instance style as Trindade.

        Size capacities come from inst.S or inst.capacities (machine-keyed or
        ordered, with an optional leading placeholder), or from inst.Smin.
        The optional `inst.horizon` caps the schedule. `n_batches` is retained
        for compatibility, while the number of batches remains a model decision.
        """
        sizes, times, capacities, horizon = _instance_data(inst)
        mdl = gp.Model("dpflow_time", env=env)

        g, idle, finish, x, f, supply = {}, {}, {}, {}, {}, {}
        for m in (1, 2):
            machine_g, machine_idle, machine_finish, machine_x = _temporal_path(
                mdl, m, times, horizon
            )
            machine_f, machine_supply = _packing_flows(
                mdl, m, sizes, times[m], capacities[m], machine_g, machine_x
            )
            g.update(machine_g)
            idle.update(machine_idle)
            finish.update(machine_finish)
            x.update(machine_x)
            f.update(machine_f)
            supply.update(machine_supply)
        waiting = _waiting_flow(mdl, len(sizes), horizon, x)
        mdl.setObjective(
            gp.quicksum(t * var for (m, t), var in finish.items() if m == 2),
            GRB.MINIMIZE,
        )
        return mdl, {"g": g, "idle": idle, "finish": finish, "x": x, "f": f,
                     "supply": supply, "waiting": waiting, "horizon": horizon}

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[MatinBatch]:
        """Recover both machine schedules from the selected assignments."""
        jobs_by_batch = defaultdict(list)
        for (m, t, d, j), var in v["x"].items():
            if var.X > 0.5:
                jobs_by_batch[m, t, d].append(j)
        batches: list[MatinBatch] = []
        for (m, t, d), jobs in sorted(jobs_by_batch.items()):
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


_model = DpflowTime()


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
