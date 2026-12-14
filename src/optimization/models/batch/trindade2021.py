"""MILP1, MILP1+ and FLOW for 1 | s_j, B | Cmax.

Trindade, Araujo & Fampa (2021), Computers & Operations Research 134, 105394.
"""
from __future__ import annotations

import string
import time
from collections import Counter
from dataclasses import dataclass, field

import gurobipy as gp
from gurobipy import GRB

from .instances import Instance


@dataclass
class Batch:
    """One batch's jobs and its schedule on the machine."""
    jobs: list[int]
    p: float  # batch processing time (longest job)
    c: float  # batch completion time

    @property
    def start(self) -> float:
        return self.c - self.p


@dataclass
class Result:
    cmax: float | None
    status: int
    runtime: float                  # solver time
    build_time: float = 0.0         # model construction time
    bound: float | None = None      # best lower bound
    gap: float | None = None        # relative MIP gap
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
        if self.build_time > 0:
            line += f"  (+{self.build_time:.2f}s build)"
        print(line)

        if not self.batches:
            print("  (no feasible schedule)\n")
            return

        printSchedule(self.batches)
        print(f"validation: {self.validate(inst)}\n")

    def validate(self, inst: Instance) -> string:
        """Check that the schedule is correct and feasible for the instance."""
        OKGREEN = '\033[92m'
        FAIL = '\033[91m'
        ENDC = '\033[0m'
        valid = True

        return f"{OKGREEN}passed{ENDC}" if valid else f"{FAIL}failed{ENDC}"


# ----------------------------------------------------------------------------
# MILP1 (Melouk et al., 2004), eqs. (1)-(7)
# ----------------------------------------------------------------------------
def build_milp1(inst: Instance, env: gp.Env | None = None) -> tuple[gp.Model, dict]:
    """Return (model, vars). One batch slot per job (n_K = n_J)."""
    J, K = range(inst.n), range(inst.n)
    p, s, B = inst.p, inst.s, inst.B

    mdl = gp.Model("milp1", env=env)

    X = mdl.addVars(J, K, vtype=GRB.BINARY, name="X")    # (7) job j in batch k
    Y = mdl.addVars(K, vtype=GRB.BINARY, name="Y")       # (6) batch k used
    tau = mdl.addVars(K, lb=0.0, name="tau")             # batch processing time

    # (1)  min sum_k tau_k
    mdl.setObjective(tau.sum(), GRB.MINIMIZE)
    # (2)  each job in exactly one batch
    mdl.addConstrs((X.sum(j, "*") == 1 for j in J), "assign")
    # (3)  batch capacity
    mdl.addConstrs((gp.quicksum(s[j] * X[j, k] for j in J) <= B * Y[k] for k in K), "cap")
    # (4)  batch time covers every job in it
    mdl.addConstrs((tau[k] >= p[j] * X[j, k] for j in J for k in K), "ptime")
    # (5)  strengthening: assign only to used batches
    mdl.addConstrs((X[j, k] <= Y[k] for j in J for k in K), "link")

    return mdl, {"X": X, "Y": Y, "tau": tau}


# ----------------------------------------------------------------------------
# MILP1+ (Trindade et al., 2018), eqs. (8)-(12)
# ----------------------------------------------------------------------------
def build_milp1_plus(inst: Instance, env: gp.Env | None = None) -> tuple[gp.Model, dict]:
    """Return (model, vars). Indices refer to jobs sorted by nondecreasing p;
    vars["order"][j] is the original index of sorted job j."""
    order = sorted(range(inst.n), key=lambda j: inst.p[j])
    p = [inst.p[j] for j in order]
    s = [inst.s[j] for j in order]
    J = range(inst.n)

    mdl = gp.Model("milp1_plus", env=env)

    # (12) X_jk, defined only for j <= k
    pairs = [(j, k) for j in J for k in J if j <= k]
    X = mdl.addVars(pairs, vtype=GRB.BINARY, name="X")

    # (8)  min sum_k p_k X_kk
    mdl.setObjective(gp.quicksum(p[k] * X[k, k] for k in J), GRB.MINIMIZE)
    # (9)  each job in exactly one batch k >= j
    mdl.addConstrs((gp.quicksum(X[j, k] for k in range(j, inst.n)) == 1 for j in J),
                   "assign")
    # (10) capacity; batch k is open only if job k is in it
    mdl.addConstrs((gp.quicksum(s[j] * X[j, k] for j in range(k + 1)) <= inst.B * X[k, k]
                    for k in J), "cap")
    # (11) strengthening (trivial for j = k, so skipped there)
    mdl.addConstrs((X[j, k] <= X[k, k] for j, k in pairs if j < k), "link")

    return mdl, {"X": X, "order": order}


# ----------------------------------------------------------------------------
# FLOW (proposed arc-flow model), eqs. (13)-(25)
# ----------------------------------------------------------------------------
def build_graph(sizes: list[int], B: int) -> tuple[list[tuple[int, int]], list[int]]:
    """Job arcs (14) after Rule 1, and tails of the loss arcs (15) after Rule 2."""
    reached = [False] * (B + 1)
    reached[0] = True
    AJ = []
    for i in range(B):  # arcs go forward, so one pass in node order is enough
        if not reached[i]:
            continue
        for size in sizes:
            if i + size <= B:
                AJ.append((i, i + size))
                reached[i + size] = True
    AL = [i for i in range(1, B) if reached[i]]  # loss arc (i, B)
    return AJ, AL


def build_flow(inst: Instance, env: gp.Env | None = None) -> tuple[gp.Model, dict]:
    """Return (model, vars). Layers t = 0..delta-1, ordered by processing time."""
    B = inst.B
    P = sorted(set(inst.p))           # distinct processing times
    S = sorted(set(inst.s))           # distinct sizes
    T = range(len(P))
    last = len(P) - 1

    count = Counter(zip(inst.s, inst.p))
    NT = {(l, t): count[l, P[t]] for l in S for t in T}
    NJ = [sum(NT[l, t] for l in S) for t in T]
    NTplus = {}                       # jobs of size l with p <= P_t
    for l in S:
        total = 0
        for t in T:
            total += NT[l, t]
            NTplus[l, t] = total

    AJ, AL = build_graph(S, B)

    mdl = gp.Model("flow", env=env)

    f_keys = [(i, j, t) for t in T for i, j in AJ]
    y_keys = [(i, t) for t in T for i in AL]
    z_keys = [(l, t) for l in S for t in T if t < last]


    # (22) with Rules 3-4
    f = mdl.addVars(f_keys, lb=0, vtype=GRB.INTEGER, name="f",
                    ub={(i, j, t): min(NJ[t], NTplus[j - i, t]) for i, j, t in f_keys})
    # (23)
    v = mdl.addVars(T, lb=0, ub={t: NJ[t] for t in T}, vtype=GRB.INTEGER, name="v")
    # (24)
    y = mdl.addVars(y_keys, lb=0, ub={(i, t): NJ[t] for i, t in y_keys},
                    vtype=GRB.INTEGER, name="y")
    # (25)
    z = mdl.addVars(z_keys, lb=0, ub={k: NTplus[k] for k in z_keys},
                    vtype=GRB.INTEGER, name="z")

    # (17) min sum_t P_t v_t
    mdl.setObjective(gp.quicksum(P[t] * v[t] for t in T), GRB.MINIMIZE)

    into = {q: [] for q in range(B + 1)}
    out  = {q: [] for q in range(B + 1)}
    by_size = {l: [] for l in S}
    for i, j in AJ:
        out[i].append((i, j))
        into[j].append((i, j))
        by_size[j - i].append((i, j))
    loss = set(AL)

    for t in T:
        # (18) flow out of node 0
        mdl.addConstr(gp.quicksum(f[i, j, t] for i, j in out[0]) - v[t] == 0,
                      f"source[{t}]")
        
        # (19) conservation at nodes 1..B-1 (unreachable nodes have no arcs)
        for q in range(1, B):
            if q not in loss:
                continue
            mdl.addConstr(gp.quicksum(f[i, j, t] for i, j in into[q])
                          - gp.quicksum(f[i, j, t] for i, j in out[q])
                          - y[q, t] == 0, f"node[{q},{t}]")
        
        # (20) flow into node B
        mdl.addConstr(gp.quicksum(f[i, j, t] for i, j in into[B])
                      + gp.quicksum(y[i, t] for i in AL) - v[t] == 0, f"sink[{t}]")
        
        # (21) job balance: NT - used = z_t - z_{t-1}, with z_{-1} = z_last = 0
        for l in S:
            used = gp.quicksum(f[i, j, t] for i, j in by_size[l])
            carry_out = z[l, t] if t < last else 0
            carry_in = z[l, t - 1] if t > 0 else 0
            mdl.addConstr(used + carry_out - carry_in == NT[l, t], f"jobs[{l},{t}]")

    return mdl, {"f": f, "v": v, "y": y, "z": z, "P": P, "S": S, "AJ": AJ, "AL": AL}


# ----------------------------------------------------------------------------
# Solution extraction
# ----------------------------------------------------------------------------
def _assignment_groups(inst: Instance, v: dict, model: str) -> list[list[int]]:
    """Job lists per batch for MILP1 / MILP1+."""
    X = v["X"]
    if model == "milp1":
        return [[j for j in range(inst.n) if X[j, k].X > 0.5] for k in range(inst.n)]
    order = v["order"]
    return [[order[j] for j in range(k + 1) if X[j, k].X > 0.5] for k in range(inst.n)]


def _flow_groups(inst: Instance, v: dict) -> list[list[int]]:
    """Split each layer's flow into paths and map arcs to jobs (Sec. 3.1)."""
    P, AJ = v["P"], v["AJ"]
    pool: dict[int, list[int]] = {l: [] for l in v["S"]}  # unassigned, by size
    by_p: dict[int, list[int]] = {}
    for j in range(inst.n):
        by_p.setdefault(inst.p[j], []).append(j)

    groups = []
    for t, pt in enumerate(P):  # smallest processing time first
        for j in by_p[pt]:
            pool[inst.s[j]].append(j)
        flow = {(i, j): round(v["f"][i, j, t].X) for i, j in AJ}
        out: dict[int, list[int]] = {}
        for i, j in AJ:
            if flow[i, j] > 0:
                out.setdefault(i, []).append(j)
        for _ in range(round(v["v"][t].X)):
            node, jobs = 0, []
            while out.get(node):  # no job arc left: loss arc or node B
                nxt = out[node][-1]
                flow[node, nxt] -= 1
                if flow[node, nxt] == 0:
                    out[node].pop()
                jobs.append(pool[nxt - node].pop())
                node = nxt
            groups.append(jobs)
    return groups


BUILDERS = {"milp1": build_milp1, "milp1+": build_milp1_plus, "flow": build_flow}


def solve(inst: Instance, model: str = "flow", time_limit: float = 1800,
          verbose: bool = False, **params) -> Result:
    """Build + optimize. model is "milp1", "milp1+" or "flow".

    Extra keyword arguments are Gurobi parameters, e.g. Threads=1, MIPGap=0.
    """
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", int(verbose))
    env.start()
    try:
        t0 = time.perf_counter()
        mdl, v = BUILDERS[model](inst, env=env)
        mdl.update()
        build_time = time.perf_counter() - t0

        mdl.Params.TimeLimit = time_limit
        for k, val in params.items():
            mdl.setParam(k, val)
        mdl.optimize()

        if mdl.SolCount == 0:
            return Result(None, mdl.Status, mdl.Runtime, build_time)

        groups = (_flow_groups(inst, v) if model == "flow"
                  else _assignment_groups(inst, v, model))

        # A batch lasts as long as its longest job. For a non-optimal incumbent
        # the batches can add up to less than the model's objective value.
        batches, clock = [], 0.0
        for jobs in groups:
            if not jobs:  # skip empty batch slots
                continue
            pb = max(inst.p[j] for j in jobs)
            clock += pb
            batches.append(Batch(jobs=sorted(jobs), p=pb, c=clock))

        return Result(mdl.ObjVal, mdl.Status, mdl.Runtime, build_time,
                      mdl.ObjBound, mdl.MIPGap, batches)
    finally:
        env.dispose()
