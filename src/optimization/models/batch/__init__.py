"""Single-machine batch scheduling models."""
from . import trindade2021
from .instances import (
    INSTANCES,
    Instance,
    chen_instance,
    example_fig4,
    get,
    muter_instance,
    new_instance,
)

__all__ = [
    "INSTANCES",
    "Instance",
    "chen_instance",
    "example_fig4",
    "get",
    "muter_instance",
    "new_instance",
    "trindade2021",
]
