import argparse
from collections import defaultdict
from functools import partial

import gurobipy as gp

from src.optimization.models.batch import instances as batch_instances
from src.optimization.models.batch.trindade2021 import solve as trindade_solve
from src.optimization.models.flowshop import instances as flow_instances
from src.optimization.models.flowshop.damodaran2004 import solve as damodaran_solve
from src.optimization.models.flowshop.liao2008 import solve as liao_solve

_STATUS = {
    gp.GRB.OPTIMAL: "optimal",
    gp.GRB.SUBOPTIMAL: "suboptimal",
    gp.GRB.INFEASIBLE: "infeasible",
    gp.GRB.INF_OR_UNBD: "inf or unbd",
    gp.GRB.UNBOUNDED: "unbounded",
    gp.GRB.TIME_LIMIT: "time limit",
    gp.GRB.INTERRUPTED: "interrupted",
}


def trindade_random_instance(n: int, dist: str = "I", seed: int | None = None):
    """Chen et al. settings (p2 = U[1,20], B = 10) behind the I/II/III labels."""
    sizes = {"I": "s2", "II": "s3", "III": "s1"}[dist]  # small, large, mixed
    return batch_instances.chen_instance(n, "p2", sizes, seed)


FLOW_MODELS = [
    ("liao2008", (flow_instances.example1, flow_instances.example2),
     flow_instances.random_instance, liao_solve),
    ("damodaran2004", (flow_instances.example1, flow_instances.example2),
     flow_instances.random_instance, damodaran_solve),
]

BATCH_MODELS = [
    (f"trindade2021-{m}", (batch_instances.example_fig4,), trindade_random_instance,
     partial(trindade_solve, model=m))
    for m in ("milp1", "milp1+", "flow")
]


def _fmt_jobs(jobs: list[int]) -> str:
    return "{" + ",".join(str(j) for j in jobs) + "}"


def _fmt_window(start: float, end: float) -> str:
    return f"[{start:g},{end:g})"


def _cases(examples, random_instance):
    return [ex() for ex in examples]# + [random_instance(8, d, seed=0) for d in ("I", "II", "III")]


def _print_schedule(batches):
    """Print the batch table for a one-machine or two-machine schedule."""
    two_machines = isinstance(batches[0].c, tuple)
    heads = ("M1 [start,end)", "M2 [start,end)") if two_machines else ("[start,end)",)

    print(f"  {'#':>2}  {'jobs':<16}" + "".join(f" {h:>16} " for h in heads))
    print(f"  {'-' * 2}  {'-' * 16}" + "".join(f" {'-' * 16} " for _ in heads))
    for k, b in enumerate(batches, 1):
        spans = zip(b.start, b.c) if two_machines else [(b.start, b.c)]
        windows = "".join(f" {_fmt_window(s, e):>16} " for s, e in spans)
        print(f"  {k:>2}  {_fmt_jobs(b.jobs):<16}{windows}")


def _print_results(results):
    """Print summary + schedule blocks grouped by problem instance."""
    by_instance: dict[str, list] = defaultdict(list)
    for entry in results:
        by_instance[entry[1].name].append(entry)

    for inst_name, group in by_instance.items():
        print(f"\n--- {inst_name} ---")
        for model_name, inst, r, exc in group:
            label = f"{model_name}/{inst.name}"
            if r is not None:
                r.printResults(inst, model_name, _print_schedule)

            if exc is not None:
                print(f"{label}  |  ERROR  |  {type(exc).__name__}: {exc}\n")


def _run_models(models):
    """Solve every (model, instance) pair, capturing failures per result."""
    results = []
    for model_name, example, random_instance, solve in models:
        for inst in _cases(example, random_instance):
            try:
                r = solve(inst, time_limit=60, verbose=True)
            except Exception as exc: 
                results.append((model_name, inst, None, exc))
            else:
                results.append((model_name, inst, r, None))
    return results


GROUPS = {
    "flowshop": [("=== FLOW MODELS ===", FLOW_MODELS)],
    "batch": [("=== BATCH MODELS ===", BATCH_MODELS)],
    "all": [("=== FLOW MODELS ===", FLOW_MODELS),
            ("=== BATCH MODELS ===", BATCH_MODELS)],
}


def main(group: str = "all") -> None:
    """Run the ``flowshop``, ``batch`` or ``all`` model groups."""
    for title, models in GROUPS[group]:
        print(title)
        _print_results(_run_models(models))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the scheduling MILP models.")
    parser.add_argument(
        "group", nargs="?", default="all", choices=tuple(GROUPS),
        help="model group to run (default: all)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(_parse_args().group)