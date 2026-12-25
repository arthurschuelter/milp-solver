"""Two-machine flow-shop batching models sharing one instance definition."""
from . import damodaran2004, liao2008, variable_batches
from .base import Batch, Flowshop, Result
from .instances import (
    INSTANCES,
    Instance,
    example1,
    example2,
    example3,
    example4,
    example_m3_1,
    example_m3_2,
    get,
    random_instance,
    random_m3_instance,
)
from .variable_batches import (
    dpflow_machines,
    dpflow_time,
    matin2017,
    variable_batches_arcflow,
    variable_batches_arcflow_general,
)

__all__ = [
    "INSTANCES",
    "Batch",
    "Flowshop",
    "Instance",
    "Result",
    "damodaran2004",
    "dpflow_machines",
    "dpflow_time",
    "example1",
    "example2",
    "example3",
    "example4",
    "example_m3_1",
    "example_m3_2",
    "get",
    "liao2008",
    "matin2017",
    "random_instance",
    "random_m3_instance",
    "variable_batches",
    "variable_batches_arcflow",
    "variable_batches_arcflow_general",
]
