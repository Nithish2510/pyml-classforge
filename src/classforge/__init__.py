"""Small, explainable binary classification tools."""

from .engine import BinaryLogisticModel, evaluate, fit

__all__ = ["BinaryLogisticModel", "fit", "evaluate"]
__version__ = "1.0.0"
