from __future__ import annotations

import threading
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy as np
from numpy.typing import ArrayLike

from architecture import NetworkConfig, validate_dataset_spec

from definitions import (
    Array, ForwardDetails, EpochMetrics, Evaluation, PathInput, ProgressCallback, Samples,
)

if TYPE_CHECKING:
    from training import Trainer


class NeuralNetwork:
    FORMAT_VERSION = 3

    def __init__(
        self, architecture: Sequence[int], learning_rate: float = 0.1,
        seed: int | None = None, *, activations: str | Sequence[str] = 'sigmoid',
        initialization: str | Sequence[str] = 'xavier_uniform', optimizer: str = 'sgd',
        momentum: float = 0.9, beta1: float = 0.9, beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        config = NetworkConfig.create(
            architecture, learning_rate, seed, activations=activations,
            initialization=initialization, optimizer=optimizer, momentum=momentum,
            beta1=beta1, beta2=beta2, epsilon=epsilon,
        )
        self._lock = threading.RLock()
        self._trainer: Trainer | None = None
        self._set_config(config)
        self.dataset_metadata: dict | None = None
        self.rng = np.random.default_rng(config.seed)
        self.setup_network()

    def _set_config(self, config: NetworkConfig) -> None:
        self.architecture = list(config.architecture)
        self.activations = list(config.activations)
        self.initializations = list(config.initializations)
        self.optimizer = config.optimizer
        self.learning_rate = config.learning_rate
        self.momentum = config.momentum
        self.beta1 = config.beta1
        self.beta2 = config.beta2
        self.epsilon = config.epsilon
        self.seed = config.seed

    @property
    def config(self) -> NetworkConfig:
        return NetworkConfig(
            tuple(self.architecture), tuple(self.activations), tuple(self.initializations),
            self.optimizer, self.learning_rate, self.momentum, self.beta1, self.beta2,
            self.epsilon, self.seed,
        )

    @classmethod
    def from_config(cls, config: NetworkConfig) -> NeuralNetwork:
        return cls(
            config.architecture, config.learning_rate, config.seed,
            activations=config.activations, initialization=config.initializations,
            optimizer=config.optimizer, momentum=config.momentum, beta1=config.beta1,
            beta2=config.beta2, epsilon=config.epsilon,
        )

    def adopt(self, candidate: NeuralNetwork) -> None:
        # Candidate is fully validated before replacing the live model.
        with self.locked(), candidate.locked():
            self._set_config(candidate.config)
            self.training_metadata = deepcopy(candidate.training_metadata)
            self.dataset_metadata = deepcopy(candidate.dataset_metadata)
            self.rng = deepcopy(candidate.rng)
            self.weights, self.biases = candidate.snapshot()
            self._step = candidate._step
            self._first = [value.copy() for value in candidate._first]
            self._second = [value.copy() for value in candidate._second]
            if self._trainer is not None:
                self._trainer.clear_history()

    def reset_optimizer(self) -> None:
        self._step = 0
        parameters = self.weights + self.biases
        self._first = [np.zeros_like(value) for value in parameters]
        self._second = [np.zeros_like(value) for value in parameters]

    @staticmethod
    def new_training_metadata(known: bool = True) -> dict:
        return {
            'epochs': 0 if known else None, 'recorded_epochs': 0,
            'last_run_epochs': 0, 'best_epoch': None, 'accuracy': None,
            'validation_accuracy': None, 'updated_at': None, 'status': 'untrained' if known else 'unknown',
        }

    def setup_network(self) -> None:
        with self._lock:
            self.training_metadata = self.new_training_metadata()
            self.weights: list[Array] = []
            self.biases: list[Array] = []
            for i, (fan_in, fan_out) in enumerate(zip(self.architecture, self.architecture[1:])):
                name = self.initializations[i]
                if name == 'auto':
                    name = 'he_normal' if self.activations[i] in ('relu', 'leaky_relu') else 'xavier_uniform'
                shape = (fan_in, fan_out)
                if name == 'xavier_uniform':
                    limit = np.sqrt(6.0 / (fan_in + fan_out))
                    weight = self.rng.uniform(-limit, limit, shape)
                elif name == 'xavier_normal':
                    weight = self.rng.normal(0, np.sqrt(2.0 / (fan_in + fan_out)), shape)
                elif name == 'he_uniform':
                    limit = np.sqrt(6.0 / fan_in)
                    weight = self.rng.uniform(-limit, limit, shape)
                elif name == 'he_normal':
                    weight = self.rng.normal(0, np.sqrt(2.0 / fan_in), shape)
                else:
                    weight = self.rng.normal(0, 0.01, shape)
                self.weights.append(weight)
                self.biases.append(np.zeros(fan_out, dtype=np.float64))
            self.reset_optimizer()

    @classmethod
    def activate(cls, values: Array, name: str) -> Array:
        if name == 'sigmoid':
            return cls.sigmoid(values)
        if name == 'tanh':
            return np.tanh(values)
        if name == 'relu':
            return np.maximum(values, 0)
        if name == 'leaky_relu':
            return np.where(values > 0, values, 0.01 * values)
        if name == 'softmax':
            return cls.softmax(values)
        if name == 'linear':
            return values.copy()
        raise ValueError('Unsupported activation.')

    @staticmethod
    def derivative(activation: Array, name: str) -> Array:
        if name == 'sigmoid':
            return activation * (1 - activation)
        if name == 'tanh':
            return 1 - activation**2
        if name == 'relu':
            return (activation > 0).astype(np.float64)
        if name == 'leaky_relu':
            return np.where(activation > 0, 1.0, 0.01)
        if name == 'linear':
            return np.ones_like(activation)
        raise ValueError('Unsupported hidden activation.')

    @staticmethod
    def sigmoid(values: ArrayLike) -> Array:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -709, 709)))

    @staticmethod
    def softmax(values: Array) -> Array:
        shifted = values - np.max(values, axis=-1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=-1, keepdims=True)

    @staticmethod
    def cross_entropy(logits: ArrayLike, expected: ArrayLike) -> float:
        logits = np.asarray(logits, dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        if logits.ndim == 1:
            logits = np.atleast_2d(logits)
            expected = np.atleast_2d(expected)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        losses = np.log(np.exp(shifted).sum(axis=-1)) - np.sum(expected * shifted, axis=-1)
        return float(np.mean(losses))

    def _validate_input(self, values: ArrayLike) -> Array:
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.architecture[0],) or not np.isfinite(values).all():
            raise ValueError('Invalid input dimensions or values.')
        return values

    def _validate_target(self, expected: ArrayLike) -> Array:
        expected = np.asarray(expected, dtype=np.float64)
        if (
            expected.shape != (self.architecture[-1],)
            or not np.isfinite(expected).all()
            or np.any(expected < 0)
            or not np.isclose(expected.sum(), 1.0)
        ):
            raise ValueError('Invalid target distribution.')
        return expected

    def _forward(self, inputs: ArrayLike) -> tuple[list[Array], Array]:
        activations = [np.asarray(inputs, dtype=np.float64)]
        logits = activations[0]

        for index, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            logits = activations[-1] @ weights + biases
            activation = self.activate(logits, self.activations[index])
            activations.append(activation)

        return activations, logits

    def forward_details(self, inputs: ArrayLike) -> ForwardDetails:
        with self._lock:
            inputs = self._validate_input(inputs)
            activations, logits = self._forward(inputs)
            probabilities = np.asarray(activations[-1], dtype=np.float64)
            prediction = int(np.argmax(probabilities))
            return {
                'input': inputs.copy(),
                'hidden_activations': [
                    np.asarray(layer, dtype=np.float64).copy() for layer in activations[1:-1]
                ],
                'output': probabilities.copy(),
                'logits': np.asarray(logits, dtype=np.float64).copy(),
                'prediction': prediction,
                'confidence': float(probabilities[prediction]),
            }

    def compute_output(self, inputs: ArrayLike) -> Array:
        return self.forward_details(inputs)['output']

    def predict(self, inputs: ArrayLike) -> int:
        return self.forward_details(inputs)['prediction']

    def _gradients(self, activations: list[Array], expected: Array) -> tuple[list[Array], list[Array]]:
        values = [np.atleast_2d(activation) for activation in activations]
        expected = np.atleast_2d(expected)
        deltas = [values[-1] - expected]

        for index in range(len(self.weights) - 2, -1, -1):
            activation = values[index + 1]
            delta = deltas[-1] @ self.weights[index + 1].T
            deltas.append(delta * self.derivative(activation, self.activations[index]))
        deltas.reverse()

        weight_gradients = [values[index].T @ delta / len(expected) for index, delta in enumerate(deltas)]
        bias_gradients = [delta.mean(axis=0) for delta in deltas]
        return weight_gradients, bias_gradients

    @contextmanager
    def locked(self) -> Iterator[None]:
        with self._lock:
            yield
    def train_batch(self, inputs: Array, targets: Array) -> None:
        with self._lock:
            activations, _ = self._forward(inputs)
            weight_gradients, bias_gradients = self._gradients(activations, targets)
            gradients = weight_gradients + bias_gradients
            # Compute every update before changing any parameter (failed batches are atomic).
            if not all(np.isfinite(gradient).all() for gradient in gradients):
                raise ValueError('Non-finite gradients; reduce the learning rate or change initialization.')
            step = self._step + 1
            first, second, parameters = [], [], []
            with np.errstate(over='ignore', invalid='ignore'):
                for i, (parameter, gradient) in enumerate(zip(self.weights + self.biases, gradients)):
                    m, v = self._first[i], self._second[i]
                    if self.optimizer == 'momentum':
                        m = self.momentum * m + gradient
                        update = m
                    elif self.optimizer == 'rmsprop':
                        v = self.beta2 * v + (1 - self.beta2) * gradient**2
                        update = gradient / (np.sqrt(v) + self.epsilon)
                    elif self.optimizer == 'adam':
                        m = self.beta1 * m + (1 - self.beta1) * gradient
                        v = self.beta2 * v + (1 - self.beta2) * gradient**2
                        update = (m / (1 - self.beta1**step)) / (np.sqrt(v / (1 - self.beta2**step)) + self.epsilon)
                    else:
                        update = gradient
                    first.append(m)
                    second.append(v)
                    parameters.append(parameter - self.learning_rate * update)
            if not all(np.isfinite(value).all() for value in parameters + first + second):
                raise ValueError('Non-finite update; reduce the learning rate.')
            count = len(self.weights)
            self.weights, self.biases = parameters[:count], parameters[count:]
            self._first, self._second, self._step = first, second, step

    def training_snapshot(self) -> dict:
        with self.locked():
            return {
                'parameters': self.snapshot(), 'step': self._step,
                'first': [value.copy() for value in self._first],
                'second': [value.copy() for value in self._second],
                'rng': deepcopy(self.rng.bit_generator.state),
            }

    def restore_training(self, state: dict) -> None:
        with self.locked():
            self.restore(state['parameters'])
            self._step = state['step']
            self._first = [value.copy() for value in state['first']]
            self._second = [value.copy() for value in state['second']]
            self.rng.bit_generator.state = deepcopy(state['rng'])

    def snapshot(self) -> tuple[list[Array], list[Array]]:
        with self._lock:
            return (
                [weight.copy() for weight in self.weights],
                [bias.copy() for bias in self.biases],
            )
    def restore(self, parameters: tuple[list[Array], list[Array]]) -> None:
        with self._lock:
            self.weights = [value.copy() for value in parameters[0]]
            self.biases = [value.copy() for value in parameters[1]]
            self.reset_optimizer()


    @property
    def trainer(self) -> Trainer:
        if self._trainer is None:
            from training import Trainer
            self._trainer = Trainer(self)
        return self._trainer

    @property
    def cancel_training(self) -> bool:
        return self.trainer.cancel_training

    @cancel_training.setter
    def cancel_training(self, value: bool) -> None:
        self.trainer.cancel_training = value


    @property
    def history(self) -> list[EpochMetrics]:
        return self.trainer.history

    @history.setter
    def history(self, value: list[EpochMetrics]) -> None:
        self.trainer.history = value


    @property
    def best_epoch(self) -> int | None:
        return self.trainer.best_epoch

    @best_epoch.setter
    def best_epoch(self, value: int | None) -> None:
        self.trainer.best_epoch = value


    @property
    def stopped_early(self) -> bool:
        return self.trainer.stopped_early


    def train_network(
        self, training_data: Samples, epochs: int, progress_callback: ProgressCallback | None = None,
        *, validation_data: Samples | None = None, batch_size: int = 32,
        patience: int | None = None, min_delta: float = 0.0001,
    ) -> bool:
        return self.trainer.train(
            training_data, epochs, progress_callback or self.update_progress,
            validation_data=validation_data,
            batch_size=batch_size, patience=patience, min_delta=min_delta,
        )


    def evaluate(self, data: Samples, include_confusion: bool = False) -> Evaluation:
        return evaluate(self, data, include_confusion)


    def load_training_data(
        self, filename: PathInput
    ) -> tuple[list[tuple[Array, Array]], int, int]:
        from dataset import load_json_dataset

        return load_json_dataset(filename, self.architecture[0], self.architecture[-1])


    @staticmethod
    def update_progress(
        progress: float, epoch: int, epochs: int, eta: float, metrics: EpochMetrics
    ) -> None:
        from training import Trainer

        Trainer.update_progress(progress, epoch, epochs, eta, metrics)

    def save_weights(self, filename: PathInput) -> None:
        ModelStore.save(self, filename)


    def load_weights(self, filename: PathInput) -> None:
        ModelStore.load(self, filename)



def prepare_data(data: Samples, architecture: list[int]) -> tuple[Array, Array]:
    if hasattr(data, 'arrays'):
        inputs, targets = data.arrays()
        count = len(inputs)
    else:
        samples = list(data)
        if not samples:
            raise ValueError('Dataset is empty.')
        inputs, targets = map(lambda values: np.asarray(values, dtype=np.float64), zip(*samples))
        count = len(samples)
    if not count:
        raise ValueError('Dataset is empty.')
    if inputs.shape != (count, architecture[0]) or not np.isfinite(inputs).all():
        raise ValueError('Invalid dataset inputs.')
    if (
        targets.shape != (count, architecture[-1])
        or not np.isfinite(targets).all()
        or np.any(targets < 0)
        or not np.allclose(targets.sum(axis=1), 1.0)
    ):
        raise ValueError('Invalid dataset targets.')
    return inputs, targets



def compute_metrics(network: NeuralNetwork, inputs: Array, targets: Array) -> Evaluation:
    predictions = np.empty(len(inputs), dtype=np.int64)
    total_loss = 0.
    for offset in range(0, len(inputs), 512):
        batch = inputs[offset:offset + 512]
        activations, logits = network._forward(batch)
        predictions[offset:offset + len(batch)] = activations[-1].argmax(axis=1)
        total_loss += network.cross_entropy(logits, targets[offset:offset + len(batch)]) * len(batch)
    expected = targets.argmax(axis=1)
    return {'loss': total_loss / len(inputs), 'accuracy': float(np.mean(predictions == expected)),
            'predictions': predictions, 'expected': expected}




def evaluate(network: NeuralNetwork, data: Samples, include_confusion: bool = False) -> Evaluation:
    inputs, targets = prepare_data(data, network.architecture)
    with network.locked():
        metrics = compute_metrics(network, inputs, targets)
    if include_confusion:
        matrix = np.zeros((network.architecture[-1], network.architecture[-1]), dtype=int)
        for expected, predicted in zip(metrics['expected'], metrics['predictions']):
            matrix[int(expected), int(predicted)] += 1
        metrics['confusion_matrix'] = matrix
    return metrics



class ModelStore:
    FORMAT_VERSION = 3

    @classmethod
    def save(cls, network: NeuralNetwork, filename: PathInput) -> None:
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with network.locked():
            data = {
                'format_version': cls.FORMAT_VERSION,
                'config': network.config.to_dict(),
                'training': deepcopy(network.training_metadata),
                'dataset': validate_dataset_spec(network.dataset_metadata, network.architecture),
                'saved_at': datetime.now(timezone.utc).isoformat(),
                'weights': [weight.tolist() for weight in network.weights],
                'biases': [bias.tolist() for bias in network.biases],
                'optimizer_state': {
                    'step': network._step,
                    'first': [value.tolist() for value in network._first],
                    'second': [value.tolist() for value in network._second],
                },
                'rng_state': network.rng.bit_generator.state,
            }
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    'w', dir=path.parent, prefix=f'.{path.stem}_', suffix=path.suffix,
                    delete=False, encoding='utf-8',
                ) as file:
                    temporary_path = Path(file.name)
                    json.dump(data, file, allow_nan=False)
                os.replace(temporary_path, path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    @classmethod
    def configuration(cls, data: dict) -> NetworkConfig:
        if not isinstance(data, dict) or type(data.get('format_version')) is not int:
            raise ValueError('Invalid model document.')
        version = data['format_version']
        if version == 2:
            if data.get('hidden_activation') != 'sigmoid' or data.get('output_activation') != 'softmax':
                raise ValueError('Unsupported legacy activations.')
            if not isinstance(data.get('architecture'), list):
                raise ValueError('Invalid legacy architecture.')
            config = NetworkConfig.create(data['architecture'], data.get('learning_rate', 0.1))
        elif version == cls.FORMAT_VERSION:
            config = NetworkConfig.from_dict(data.get('config'))
        else:
            raise ValueError('Unsupported model format.')
        return config

    @staticmethod
    def training_info(data: dict) -> dict:
        raw = data.get('training')
        if raw is None:
            return NeuralNetwork.new_training_metadata(known=False)
        if not isinstance(raw, dict):
            raise ValueError('Invalid training metadata.')
        metadata = {**NeuralNetwork.new_training_metadata(known=False), **raw}
        for key in ('epochs', 'recorded_epochs', 'last_run_epochs', 'best_epoch'):
            value = metadata[key]
            if value is None and key in ('epochs', 'best_epoch'):
                continue
            if type(value) is not int or value < 0:
                raise ValueError('Invalid epoch metadata.')
        for key in ('accuracy', 'validation_accuracy'):
            value = metadata[key]
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not np.isfinite(value) or not 0 <= value <= 1):
                raise ValueError('Invalid training accuracy metadata.')
        updated_at = metadata['updated_at']
        if updated_at is not None:
            try:
                datetime.fromisoformat(updated_at)
            except (TypeError, ValueError) as error:
                raise ValueError('Invalid training date.') from error
        if metadata['status'] not in ('unknown', 'untrained', 'training', 'cancelled', 'completed', 'early_stopped'):
            raise ValueError('Invalid training status.')
        return metadata

    @classmethod
    def describe(cls, filename: PathInput) -> dict:
        path = Path(filename)
        with path.open(encoding='utf-8-sig') as file:
            data = json.load(file)
        config = cls.configuration(data)
        training = cls.training_info(data)
        stat = path.stat()
        saved_at = datetime.fromtimestamp(stat.st_mtime, timezone.utc)
        if data.get('saved_at') is not None:
            try:
                saved_at = datetime.fromisoformat(data['saved_at'])
            except (TypeError, ValueError) as error:
                raise ValueError('Invalid model save date.') from error
        return {
            'name': path.name, 'size': stat.st_size, 'saved_at': saved_at,
            'config': config, 'training': training, 'format_version': data['format_version'],
            'dataset': validate_dataset_spec(data.get('dataset'), config.architecture),
        }

    @classmethod
    def read(cls, filename: PathInput) -> NeuralNetwork:
        with Path(filename).open(encoding='utf-8-sig') as file:
            data = json.load(file)
        config = cls.configuration(data)
        version = data['format_version']
        candidate = NeuralNetwork.from_config(config)
        candidate.training_metadata = cls.training_info(data)
        candidate.dataset_metadata = validate_dataset_spec(data.get('dataset'), config.architecture)
        for key in ('weights', 'biases'):
            raw = data.get(key)
            if not isinstance(raw, list) or len(raw) != len(config.architecture) - 1:
                raise ValueError(f'Invalid number of {key}.')
            arrays = []
            for i, value in enumerate(raw):
                try:
                    array = np.asarray(value, dtype=np.float64)
                except (TypeError, ValueError) as error:
                    raise ValueError(f'Invalid {key}.') from error
                shape = (config.architecture[i], config.architecture[i + 1]) if key == 'weights' else (config.architecture[i + 1],)
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f'Invalid {key} in layer {i + 1}.')
                arrays.append(array)
            setattr(candidate, key, arrays)
        candidate.reset_optimizer()
        if version == 3:
            state = data.get('optimizer_state')
            if not isinstance(state, dict) or type(state.get('step')) is not int or state['step'] < 0:
                raise ValueError('Invalid optimizer step.')
            parameters = candidate.weights + candidate.biases
            for key, attribute in (('first', '_first'), ('second', '_second')):
                raw = state.get(key)
                if not isinstance(raw, list) or len(raw) != len(parameters):
                    raise ValueError('Invalid optimizer state.')
                arrays = [np.asarray(value, dtype=np.float64) for value in raw]
                if any(array.shape != parameter.shape or not np.isfinite(array).all()
                       or (key == 'second' and np.any(array < 0))
                       for array, parameter in zip(arrays, parameters)):
                    raise ValueError('Invalid optimizer moments.')
                setattr(candidate, attribute, arrays)
            candidate._step = state['step']
            try:
                candidate.rng.bit_generator.state = data['rng_state']
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError('Invalid random generator state.') from error
        return candidate

    @classmethod
    def load(cls, network: NeuralNetwork, filename: PathInput) -> None:
        network.adopt(cls.read(filename))
