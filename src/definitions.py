from collections.abc import Callable, Iterable
from os import PathLike
from typing import NotRequired, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]
IndexArray: TypeAlias = NDArray[np.int64]
PathInput: TypeAlias = str | PathLike[str]
Samples: TypeAlias = Iterable[tuple[Array, Array]]


class EpochMetrics(TypedDict):
    epoch: int
    loss: float
    accuracy: float
    validation_loss: NotRequired[float]
    validation_accuracy: NotRequired[float]


class Evaluation(TypedDict):
    loss: float
    accuracy: float
    predictions: IndexArray
    expected: IndexArray
    confusion_matrix: NotRequired[IndexArray]
    split: NotRequired[str]


class ForwardDetails(TypedDict):
    input: Array
    hidden_activations: list[Array]
    output: Array
    logits: Array
    prediction: int
    confidence: float


class DigitSample(TypedDict):
    split: str
    local_index: int
    global_index: int
    input: Array
    target: Array
    label: int | None
    image: Array


class Probe(DigitSample):
    hidden_activations: list[Array]
    output: Array
    logits: Array
    prediction: int
    confidence: float
    contributions: list[tuple[int, float]]
    layer_values: list[Array]
    node_indices: list[list[int]]
    connections: list[list[tuple[int, int, float]]]
    output_bias: float


class TrainingSettings(TypedDict):
    epochs: int
    rate: float
    batch: int
    patience: int
    autosave: bool


ProgressCallback: TypeAlias = Callable[[float, int, int, float, EpochMetrics], None]

VERSION = '1.6.0'
