from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections.abc import Sequence
import math

ACTIVATIONS = ('sigmoid', 'tanh', 'relu', 'leaky_relu', 'linear')
INITIALIZATIONS = ('auto', 'xavier_uniform', 'xavier_normal', 'he_uniform', 'he_normal', 'normal')
OPTIMIZERS = ('sgd', 'momentum', 'rmsprop', 'adam')
MAX_HIDDEN_LAYERS = 8
MAX_NEURONS = 1024
MAX_PARAMETERS = 2_000_000
MAX_INPUTS = 4096


@dataclass(frozen=True)
class NetworkConfig:
    architecture: tuple[int, ...] = (64, 16, 10)
    activations: tuple[str, ...] = ('sigmoid', 'softmax')
    initializations: tuple[str, ...] = ('xavier_uniform', 'xavier_uniform')
    optimizer: str = 'sgd'
    learning_rate: float = 0.1
    momentum: float = 0.9
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    seed: int | None = None

    def __post_init__(self) -> None:
        sizes = self.architecture
        if not 2 <= len(sizes) <= MAX_HIDDEN_LAYERS + 2:
            raise ValueError(f'Use 0 to {MAX_HIDDEN_LAYERS} hidden layers.')
        if type(sizes[0]) is not int or not 1 <= sizes[0] <= MAX_INPUTS:
            raise ValueError(f'Input size must be an integer from 1 to {MAX_INPUTS}.')
        if any(type(n) is not int or not 1 <= n <= MAX_NEURONS for n in sizes[1:]):
            raise ValueError(f'Dense layer sizes must be integers from 1 to {MAX_NEURONS}.')
        if len(self.activations) != len(sizes) - 1 or self.activations[-1] != 'softmax':
            raise ValueError('Specify one activation per dense layer; output must be softmax.')
        if any(name not in ACTIVATIONS for name in self.activations[:-1]):
            raise ValueError('Unsupported hidden activation.')
        if len(self.initializations) != len(sizes) - 1 or any(
            name not in INITIALIZATIONS for name in self.initializations
        ):
            raise ValueError('Specify a supported initialization for each dense layer.')
        if self.optimizer not in OPTIMIZERS:
            raise ValueError('Unsupported optimizer.')
        for name in ('learning_rate', 'epsilon'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite.')
        for name in ('momentum', 'beta1', 'beta2'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f'{name} must be in [0, 1).')
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**32):
            raise ValueError('Seed must be an integer from 0 to 4294967295, or None.')
        if self.parameter_count > MAX_PARAMETERS:
            raise ValueError(f'Use at most {MAX_PARAMETERS:,} parameters.')

    def for_dataset(self, inputs: int, classes: int) -> NetworkConfig:
        sizes = [inputs, *self.architecture[1:-1], classes]
        while sum((a + 1) * b for a, b in zip(sizes, sizes[1:])) > MAX_PARAMETERS:
            if not sizes[1:-1] or max(sizes[1:-1]) <= 1:
                raise ValueError('Dataset dimensions exceed the parameter budget.')
            index = max(range(1, len(sizes) - 1), key=lambda i: sizes[i])
            sizes[index] = max(1, sizes[index] // 2)
        return replace(self, architecture=tuple(sizes))

    @property
    def parameter_count(self) -> int:
        return sum((a + 1) * b for a, b in zip(self.architecture, self.architecture[1:]))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> NetworkConfig:
        if not isinstance(data, dict):
            raise ValueError('Invalid network configuration.')
        values = data.copy()
        for key in ('architecture', 'activations', 'initializations'):
            if not isinstance(values.get(key), (list, tuple)):
                raise ValueError(f'Invalid {key}.')
            values[key] = tuple(values[key])
        try:
            return cls(**values)
        except TypeError as error:
            raise ValueError('Invalid network configuration fields.') from error

    @classmethod
    def create(
        cls, architecture: Sequence[int], learning_rate: float = 0.1,
        seed: int | None = None, *, activations: str | Sequence[str] = 'sigmoid',
        initialization: str | Sequence[str] = 'xavier_uniform', optimizer: str = 'sgd',
        momentum: float = 0.9, beta1: float = 0.9, beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> NetworkConfig:
        sizes = tuple(architecture)
        functions = (activations,) * (len(sizes) - 2) + ('softmax',) if isinstance(activations, str) else tuple(activations)
        initializers = (initialization,) * (len(sizes) - 1) if isinstance(initialization, str) else tuple(initialization)
        return cls(sizes, functions, initializers, optimizer, learning_rate, momentum, beta1, beta2, epsilon, seed)


def validate_dataset_spec(raw: dict | None, architecture: Sequence[int]) -> dict | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError('Invalid dataset descriptor.')
    shape, classes = raw.get('image_shape'), raw.get('class_names')
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2
            or any(type(n) is not int or not 1 <= n <= 64 for n in shape)
            or shape[0] * shape[1] != architecture[0]):
        raise ValueError('Dataset image dimensions do not match model inputs.')
    if (not isinstance(classes, (list, tuple)) or len(classes) != architecture[-1]
            or any(not isinstance(n, str) or not n or len(n) > 256 for n in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError('Dataset classes do not match model outputs.')
    if any(not isinstance(raw.get(key), str) or not raw[key] for key in ('key', 'name')):
        raise ValueError('Invalid dataset name.')
    if raw.get('preprocessing', 'auto') not in ('auto', 'on', 'off'):
        raise ValueError('Invalid image preprocessing.')
    return {'key': raw['key'], 'name': raw['name'], 'image_shape': list(shape),
            'class_names': list(classes), 'preprocessing': raw.get('preprocessing', 'auto')}
