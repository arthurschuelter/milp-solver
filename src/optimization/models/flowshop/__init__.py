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
    get,
    random_instance,
)

__all__ = [
    "INSTANCES",
    "Batch",
    "Flowshop",
    "Instance",
    "Result",
    "damodaran2004",
    "example1",
    "example2",
    "example3",
    "example4",
    "get",
    "liao2008",
    "random_instance",
    "variable_batches",
]
