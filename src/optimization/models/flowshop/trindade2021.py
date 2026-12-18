"""Arc-flow MILP for F2 | p-batch, s_j | Cmax.

Extension (not in the paper) of the arc-flow model of Trindade, de Araujo &
Fampa (2021) for 1 | s_j, B | Cmax to the two-machine flow shop.

Differences from the one-machine model:
  * a batch type is a pair (a, b) = (max p_j1, max p_j2), so there is one layer
    per pair of distinct M1 / M2 processing times;
  * job j fits in layer (a, b) iff p_j1 <= a and p_j2 <= b, a partial order, so
    unplaced jobs are carried along a grid (one carry variable per direction);
  * the makespan depends on the batch order. Batches of one layer are alike
    and, by Johnson's rule, the best order of the layers is known beforehand,
    so Cmax is bounded through the critical path of that fixed order.
"""
from __future__ import annotations

from collections import Counter

import gurobipy as gp
from gurobipy import GRB

from .arc_flow import build_graph
from .base import Batch, Flowshop, Result
from .instances import Instance


def _johnson_key(p: tuple[float, float]) -> tuple:
    """Johnson's rule: a <= b first by increasing a, then the rest by decreasing b."""
    a, b = p
    return (0, a, b) if a <= b else (1, -b, a)


class Trindade2021(Flowshop):
    """Arc-flow formulation, layer (ia, ib) <-> batches of duration (A[ia], Q[ib])."""

    name = "trindade_2021_f2"

    def build_model(
        self,
        inst: Instance,
        n_batches: int | None = None,
        env: gp.Env | None = None,
    ) -> tuple[gp.Model, dict]:
        """Return (model, vars). n_batches is unused: the number of batches is
        the flow on the feedback arcs, and is kept only for a common signature."""
        J = range(inst.n)
        s, p1, p2 = inst.s, inst.p[1], inst.p[2]
        B = inst.Smin  # same batch on both machines, so the smaller capacity applies
        if max(s) > B:
            raise ValueError("every job size must satisfy s_j <= min(S_1, S_2)")

        A = sorted(set(p1))   # distinct M1 times
        Q = sorted(set(p2))   # distinct M2 times
        S = sorted(set(s))    # distinct sizes
        na, nq = len(A), len(Q)
        ia_of = {a: i for i, a in enumerate(A)}
        ib_of = {q: i for i, q in enumerate(Q)}
        layers = [(ia, ib) for ia in range(na) for ib in range(nq)]  # topological

        # NT[l, ia, ib]: jobs of size S_l with (p1, p2) = (A[ia], Q[ib]); they
        # enter the stock at that layer.
        NT = Counter((s[j], ia_of[p1[j]], ib_of[p2[j]]) for j in J)
        # NTp[l, ia, ib]: same with p1 <= A[ia] and p2 <= Q[ib] (2-D prefix sum).
        NTp: dict[tuple[int, int, int], int] = {}
        for l in S:
            for ia, ib in layers:
                NTp[l, ia, ib] = (NT[l, ia, ib]
                                  + (NTp[l, ia - 1, ib] if ia else 0)
                                  + (NTp[l, ia, ib - 1] if ib else 0)
                                  - (NTp[l, ia - 1, ib - 1] if ia and ib else 0))

        # Some optimal solution has every batch lasting exactly (max p1, max p2).
        # Then a batch of layer (a, b) holds a job with p1 = a (so p2 <= b) and
        # one with p2 = b (so p1 <= a): other layers get no batch variables
        # (they still carry jobs). Batches also need distinct such jobs.
        N1 = Counter(ia_of[a] for a in p1)
        N2 = Counter(ib_of[q] for q in p2)
        min_p2 = {a: min(p2[j] for j in J if p1[j] == a) for a in A}
        min_p1 = {q: min(p1[j] for j in J if p2[j] == q) for q in Q}
        active = [(ia, ib) for ia, ib in layers
                  if min_p2[A[ia]] <= Q[ib] and min_p1[Q[ib]] <= A[ia]]
        on = set(active)
        NB = {t: min(N1[t[0]], N2[t[1]]) for t in active}  # max batches per layer

        AJ, AL = build_graph(S, B)

        mdl = gp.Model("trindade_2021_f2", env=env)

        # All variables are integer and nonnegative (the paper only states the
        # upper bounds (22)-(25); without lb = 0 the model is wrong).
        f_keys = [(i, j, ia, ib) for ia, ib in active for i, j in AJ]
        y_keys = [(i, ia, ib) for ia, ib in active for i in AL]
        zA_keys = [(l, ia, ib) for l in S for ia in range(na - 1) for ib in range(nq)]
        zB_keys = [(l, ia, ib) for l in S for ia in range(na) for ib in range(nq - 1)]

        # f_ijt: flow on job arc (i, j) of layer (ia, ib), with Rules 3-4 as bounds
        f = mdl.addVars(f_keys, lb=0, vtype=GRB.INTEGER, name="f",
                        ub={(i, j, ia, ib): min(NB[ia, ib], NTp[j - i, ia, ib])
                            for i, j, ia, ib in f_keys})
        # y_it: flow on loss arc (i, B)
        y = mdl.addVars(y_keys, lb=0, vtype=GRB.INTEGER, name="y",
                        ub={(i, ia, ib): NB[ia, ib] for i, ia, ib in y_keys})
        # v_t: flow on feedback arc = number of batches of duration (A[ia], Q[ib])
        v = mdl.addVars(active, lb=0, vtype=GRB.INTEGER, name="v",
                        ub={t: NB[t] for t in active})
        # w_t = 1 iff layer t is used (v_t >= 1)
        w = mdl.addVars(active, vtype=GRB.BINARY, name="w")
        # zA / zB: jobs of size l left unplaced after layer (ia, ib), passed to
        # the layer with the next larger M1 time / the next larger M2 time
        zA = mdl.addVars(zA_keys, lb=0, vtype=GRB.INTEGER, name="zA",
                         ub={k: NTp[k] for k in zA_keys})
        zB = mdl.addVars(zB_keys, lb=0, vtype=GRB.INTEGER, name="zB",
                         ub={k: NTp[k] for k in zB_keys})
        Cmax = mdl.addVar(lb=0, name="Cmax")

        # (17') min Cmax
        mdl.setObjective(Cmax, GRB.MINIMIZE)

        into = {q: [] for q in range(B + 1)}
        out = {q: [] for q in range(B + 1)}
        by_size = {l: [] for l in S}
        for i, j in AJ:
            out[i].append((i, j))
            into[j].append((i, j))
            by_size[j - i].append((i, j))
        loss = set(AL)

        for ia, ib in active:
            t = (ia, ib)
            # (18) flow out of node 0 equals the number of batches
            mdl.addConstr(gp.quicksum(f[i, j, ia, ib] for i, j in out[0]) - v[t] == 0,
                          f"source[{ia},{ib}]")
            # (19) flow conservation at nodes 1..B-1 (unreachable nodes have no arcs)
            for q in range(1, B):
                if q not in loss:
                    continue
                mdl.addConstr(gp.quicksum(f[i, j, ia, ib] for i, j in into[q])
                              - gp.quicksum(f[i, j, ia, ib] for i, j in out[q])
                              - y[q, ia, ib] == 0, f"node[{q},{ia},{ib}]")
            # (20) flow into node B equals the number of batches
            mdl.addConstr(gp.quicksum(f[i, j, ia, ib] for i, j in into[B])
                          + gp.quicksum(y[i, ia, ib] for i in AL) - v[t] == 0,
                          f"sink[{ia},{ib}]")

        # (21') job balance on the grid of layers, for each size l:
        #   NT + carried in from (ia-1, ib) and (ia, ib-1)
        #      = placed in (ia, ib) + carried out to (ia+1, ib) and (ia, ib+1)
        # Layers without batch variables only pass jobs on.
        for ia, ib in layers:
            for l in S:
                lhs = []
                if (ia, ib) in on:
                    lhs += [f[i, j, ia, ib] for i, j in by_size[l]]
                if ia < na - 1:
                    lhs.append(zA[l, ia, ib])
                if ib < nq - 1:
                    lhs.append(zB[l, ia, ib])
                incoming = []
                if ia > 0:
                    incoming.append(zA[l, ia - 1, ib])
                if ib > 0:
                    incoming.append(zB[l, ia, ib - 1])
                if lhs or incoming:
                    mdl.addConstr(gp.quicksum(lhs) - gp.quicksum(incoming)
                                  == NT[l, ia, ib], f"jobs[{l},{ia},{ib}]")

        # Valid inequalities: every batch holds its own job with p1 = a and its
        # own job with p2 = b.
        for ia in range(na):
            mdl.addConstr(gp.quicksum(v[t] for t in active if t[0] == ia) <= N1[ia],
                          f"cnt1[{ia}]")
        for ib in range(nq):
            mdl.addConstr(gp.quicksum(v[t] for t in active if t[1] == ib) <= N2[ib],
                          f"cnt2[{ib}]")

        # (w) w_t = [v_t >= 1]
        mdl.addConstrs((w[t] <= v[t] for t in active), "w_lo")
        mdl.addConstrs((v[t] <= NB[t] * w[t] for t in active), "w_hi")

        # (12') Cmax >= critical path of the Johnson order of the layers.
        # With batches in Johnson order, Cmax = max_k (sum_{i<=k} a_i + sum_{i>=k} b_i).
        # Copies inside a layer are alike, and the expression is linear in the
        # copy index, so only the first and the last copy of a layer matter.
        order = (sorted((t for t in active if A[t[0]] <= Q[t[1]]),
                        key=lambda t: (A[t[0]], Q[t[1]]))
                 + sorted((t for t in active if A[t[0]] > Q[t[1]]),
                          key=lambda t: (-Q[t[1]], A[t[0]])))
        for r, t in enumerate(order):
            a_r, b_r = A[t[0]], Q[t[1]]
            before = gp.quicksum(A[u[0]] * v[u] for u in order[:r])
            after = gp.quicksum(Q[u[1]] * v[u] for u in order[r + 1:])
            # first copy of the layer: M1 takes it, M2 then takes all its copies
            mdl.addConstr(Cmax >= before + a_r * w[t] + b_r * v[t] + after,
                          f"cmax_first[{r}]")
            # last copy: M1 takes all copies, M2 takes only the last one
            mdl.addConstr(Cmax >= before + a_r * v[t] + b_r * w[t] + after,
                          f"cmax_last[{r}]")

        vars_ = {"f": f, "y": y, "v": v, "w": w, "zA": zA, "zB": zB, "Cmax": Cmax,
                 "A": A, "Q": Q, "S": S, "AJ": AJ, "layers": layers,
                 "active": active, "order": order}
        return mdl, vars_

    def extract_batches(
        self,
        inst: Instance,
        v: dict,
        n_batches: int | None = None,
    ) -> list[Batch]:
        """Map the flows back to jobs, then rebuild the schedule.

        1. Walk the grid of layers (a topological order) moving real jobs along
           the carry variables, and place used(l, layer) jobs of size l in each.
        2. Split each layer's flow into 0 -> B paths: one path is one batch.
        3. Sequence the batches by Johnson's rule and compute the timing.
        """
        s, p1, p2 = inst.s, inst.p[1], inst.p[2]
        A, Q, S, AJ = v["A"], v["Q"], v["S"], v["AJ"]
        na, nq = len(A), len(Q)
        ia_of = {a: i for i, a in enumerate(A)}
        ib_of = {q: i for i, q in enumerate(Q)}
        on = set(v["active"])

        stock = {(ia, ib): {l: [] for l in S} for ia in range(na) for ib in range(nq)}
        for j in range(inst.n):
            stock[ia_of[p1[j]], ib_of[p2[j]]][s[j]].append(j)

        groups: list[tuple[list[int], tuple[float, float]]] = []
        for ia in range(na):
            for ib in range(nq):
                cell = stock[ia, ib]  # all arrivals are in: neighbours come first
                placed: dict[int, list[int]] = {}
                for l in S:
                    used = (sum(round(v["f"][i, j, ia, ib].X) for i, j in AJ if j - i == l)
                            if (ia, ib) in on else 0)
                    placed[l] = [cell[l].pop() for _ in range(used)]
                    if ia < na - 1:
                        for _ in range(round(v["zA"][l, ia, ib].X)):
                            stock[ia + 1, ib][l].append(cell[l].pop())
                    if ib < nq - 1:
                        for _ in range(round(v["zB"][l, ia, ib].X)):
                            stock[ia, ib + 1][l].append(cell[l].pop())

                if (ia, ib) not in on:
                    continue
                flow = {(i, j): round(v["f"][i, j, ia, ib].X) for i, j in AJ}
                nxt: dict[int, list[int]] = {}
                for i, j in AJ:
                    if flow[i, j] > 0:
                        nxt.setdefault(i, []).append(j)
                for _ in range(round(v["v"][ia, ib].X)):
                    node, jobs = 0, []
                    while nxt.get(node):  # no job arc left: loss arc or node B
                        to = nxt[node][-1]
                        flow[node, to] -= 1
                        if flow[node, to] == 0:
                            nxt[node].pop()
                        jobs.append(placed[to - node].pop())
                        node = to
                    # actual maxima; equal to (A[ia], Q[ib]) at an optimal solution
                    groups.append((sorted(jobs),
                                   (float(max(p1[j] for j in jobs)),
                                    float(max(p2[j] for j in jobs)))))

        groups.sort(key=lambda g: _johnson_key(g[1]))
        return self._schedule(
            range(len(groups)),
            lambda k: groups[k][0],
            lambda k: groups[k][1],
        )


_model = Trindade2021()


def build_model(
    inst: Instance,
    n_batches: int | None = None,
    env: gp.Env | None = None,
) -> tuple[gp.Model, dict]:
    return _model.build_model(inst, n_batches, env)


def solve(
    inst: Instance,
    n_batches: int | None = None,
    time_limit: float = 600,
    verbose: bool = False,
    **params,
) -> Result:
    """Build + optimize."""
    return _model.solve(inst, n_batches, time_limit, verbose, **params)