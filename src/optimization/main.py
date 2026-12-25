import argparse
from collections import defaultdict
from functools import partial

import gurobipy as gp

from src.optimization.models.batch import instances as batch_instances
from src.optimization.models.batch.trindade2021 import solve as trindade_solve
from src.optimization.models.flowshop import instances as flow_instances
from src.optimization.models.flowshop.base import print_schedule
from src.optimization.models.flowshop.damodaran2004 import solve as damodaran_solve
from src.optimization.models.flowshop.f2ArcFlow import solve as f2ArcFlow_solve
from src.optimization.models.flowshop.liao2008 import solve as liao_solve
from src.optimization.models.flowshop.trindade2021 import solve as trindade_flow_solve
from src.optimization.models.flowshop.variable_batches.dpflow_machines import (
    solve as dpflow_solve,
)
from src.optimization.models.flowshop.variable_batches.dpflow_time import (
    solve as dpflow_time_solve,
)
from src.optimization.models.flowshop.variable_batches.matin2017 import (
    solve as matin_solve,
)
from src.optimization.models.flowshop.variable_batches.variable_batches_arcflow import (
    solve as variable_batches_arcflow_solve,
)
from src.optimization.models.flowshop.variable_batches.variable_batches_arcflow_general import (
    solve as variable_batches_arcflow_general_solve,
)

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


_FLOW_EXAMPLES = (
    flow_instances.example1,
    flow_instances.example2,
    # flow_instances.example3,
    # flow_instances.example4,
)

FLOW_MODELS = [
    ("damodaran2004", _FLOW_EXAMPLES,
     flow_instances.random_instance, damodaran_solve),
    ("liao2008", _FLOW_EXAMPLES,
     flow_instances.random_instance, liao_solve),
    ("trindade2021-flow", _FLOW_EXAMPLES,
     flow_instances.random_instance, trindade_flow_solve),
    ("f2ArcFlow", _FLOW_EXAMPLES,
     flow_instances.random_instance, f2ArcFlow_solve),
]

# These models allow each machine to form its own batches, so they are
# validated and printed per machine rather than as shared two-machine batches.
VARIABLE_FLOW_MODELS = [
    ("matin2017", _FLOW_EXAMPLES,
     flow_instances.random_instance, matin_solve),
    ("variable_batches_arcflow", _FLOW_EXAMPLES,
     flow_instances.random_instance, variable_batches_arcflow_solve),
    ("variable_batches_arcflow_general", _FLOW_EXAMPLES,
     flow_instances.random_instance, variable_batches_arcflow_general_solve),
    ("dpflow_machines", _FLOW_EXAMPLES,
     flow_instances.random_instance, dpflow_solve),
    ("dpflow_time", _FLOW_EXAMPLES,
     flow_instances.random_instance, dpflow_time_solve),
]

_M3_EXAMPLES = (
    flow_instances.example_m3_1,
    flow_instances.example_m3_2,
    partial(flow_instances.random_m3_instance, 6, "I", seed=11, S=(10, 10, 10)),
)

M3_VARIABLE_FLOW_MODELS = [
    ("matin2017", _M3_EXAMPLES,
     flow_instances.random_instance, matin_solve),
    ("variable_batches_arcflow_general", _M3_EXAMPLES,
     flow_instances.random_instance, variable_batches_arcflow_general_solve),
]

BATCH_MODELS = [
    (f"trindade2021-{m}", (batch_instances.example_fig4,), trindade_random_instance,
     partial(trindade_solve, model=m))
    for m in ("milp1", "milp1+", "flow")
]


def _cases(examples, random_instance):
    return [ex() for ex in examples]# + [random_instance(8, d, seed=0) for d in ("I", "II", "III")]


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
                r.printResults(inst, model_name, print_schedule)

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
    "variable-flowshop": [
        ("=== VARIABLE-COMPOSITION FLOW MODELS ===", VARIABLE_FLOW_MODELS),
    ],
    "variable-flowshop-m3": [
        ("=== M=3 VARIABLE-COMPOSITION FLOW MODELS ===", M3_VARIABLE_FLOW_MODELS),
    ],
    "batch": [("=== BATCH MODELS ===", BATCH_MODELS)],
    "all": [("=== FLOW MODELS ===", FLOW_MODELS),
            ("=== VARIABLE-COMPOSITION FLOW MODELS ===", VARIABLE_FLOW_MODELS),
            ("=== M=3 VARIABLE-COMPOSITION FLOW MODELS ===", M3_VARIABLE_FLOW_MODELS),
            ("=== BATCH MODELS ===", BATCH_MODELS)],
}


def main(group: str = "all") -> None:
    """Run the ``flowshop``, ``variable-flowshop``, ``variable-flowshop-m3``,
    ``batch`` or ``all`` groups."""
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