import json
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np


class NeuralNetwork:
    FORMAT_VERSION = 2

    def __init__(self, architecture, learning_rate=0.1, seed=None):
        if len(architecture) < 2 or any(
            not isinstance(size, (int, np.integer)) or size <= 0
            for size in architecture
        ):
            raise ValueError('Architecture must contain positive layer sizes.')
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Learning rate must be positive and finite.')

        self.architecture = [int(size) for size in architecture]
        self.learning_rate = float(learning_rate)
        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self.setup_network()

    @property
    def cancel_training(self):
        return self._cancel.is_set()

    @cancel_training.setter
    def cancel_training(self, value):
        if value:
            self._cancel.set()
        else:
            self._cancel.clear()

    def setup_network(self):
        with self._lock:
            self.weights = []
            self.biases = []
            for fan_in, fan_out in zip(self.architecture, self.architecture[1:]):
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                self.weights.append(self.rng.uniform(-limit, limit, (fan_in, fan_out)))
                self.biases.append(np.zeros(fan_out))

    @staticmethod
    def sigmoid(values):
        return 1.0 / (1.0 + np.exp(-np.clip(values, -709, 709)))

    @staticmethod
    def softmax(values):
        shifted = values - np.max(values, axis=-1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=-1, keepdims=True)

    @staticmethod
    def cross_entropy(logits, expected):
        shifted = logits - np.max(logits)
        return float(np.log(np.exp(shifted).sum()) - np.dot(expected, shifted))

    def _validate_input(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.architecture[0],) or not np.isfinite(values).all():
            raise ValueError('Invalid input dimensions or values.')
        return values

    def _validate_target(self, expected):
        expected = np.asarray(expected, dtype=np.float64)
        if (
            expected.shape != (self.architecture[-1],)
            or not np.isfinite(expected).all()
            or np.any(expected < 0)
            or not np.isclose(expected.sum(), 1.0)
        ):
            raise ValueError('Invalid target distribution.')
        return expected

    def load_training_data(self, filename):
        with Path(filename).open(encoding='utf-8') as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError('Dataset must be a mapping of class labels to examples.')

        samples = []
        num_classes = self.architecture[-1]
        input_dim = self.architecture[0]

        for label, examples in sorted(data.items(), key=lambda item: int(item[0])):
            digit = int(label)
            if not 0 <= digit < num_classes or not isinstance(examples, list):
                raise ValueError(f'Invalid class: {label}')

            for example in examples:
                sample = self._validate_input(np.asarray(example).reshape(-1))
                if np.any((sample < 0) | (sample > 1)):
                    raise ValueError('Dataset pixels must be between 0 and 1.')
                expected = np.zeros(num_classes)
                expected[digit] = 1.0
                samples.append((sample, expected))

        if not samples:
            raise ValueError('Dataset is empty.')

        return samples, input_dim, num_classes

    def _forward(self, inputs):
        activations = [inputs]
        logits = None

        for index, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            logits = activations[-1] @ weights + biases
            activation = (
                self.softmax(logits)
                if index == len(self.weights) - 1
                else self.sigmoid(logits)
            )
            activations.append(activation)

        return activations, logits

    def compute_output(self, inputs):
        with self._lock:
            activations, _ = self._forward(self._validate_input(inputs))
            return activations[-1]

    def _gradients(self, activations, expected):
        deltas = [None] * len(self.weights)
        deltas[-1] = activations[-1] - expected

        for index in range(len(self.weights) - 2, -1, -1):
            activation = activations[index + 1]
            deltas[index] = (
                self.weights[index + 1] @ deltas[index + 1]
            ) * activation * (1.0 - activation)

        weight_gradients = [
            np.outer(activations[index], delta)
            for index, delta in enumerate(deltas)
        ]
        return weight_gradients, deltas

    def train_network(self, training_data, epochs, progress_callback=None):
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError('Epochs must be a positive integer.')
        samples = [
            (self._validate_input(inputs), self._validate_target(expected))
            for inputs, expected in training_data
        ]
        if not samples:
            raise ValueError('Training dataset is empty.')

        start = time.monotonic()
        callback = progress_callback or self.update_progress

        with self._lock:
            for epoch in range(epochs):
                if self.cancel_training:
                    return False

                total_loss = 0.0
                for inputs, expected in samples:
                    if self.cancel_training:
                        return False

                    activations, logits = self._forward(inputs)
                    total_loss += self.cross_entropy(logits, expected)
                    weight_gradients, bias_gradients = self._gradients(activations, expected)

                    for index in range(len(self.weights)):
                        self.weights[index] -= self.learning_rate * weight_gradients[index]
                        self.biases[index] -= self.learning_rate * bias_gradients[index]

                completed = epoch + 1
                eta = (time.monotonic() - start) / completed * (epochs - completed)
                callback(completed / epochs, completed, epochs, eta, total_loss / len(samples))

        return not self.cancel_training

    @staticmethod
    def update_progress(progress, epoch, epochs, eta, loss):
        print(f'\r{epoch}/{epochs} | {progress:.1%} | Loss: {loss:.4f} | ETA: {eta:.1f}s', end='', flush=True)
        if epoch == epochs:
            print()

    def save_weights(self, filename):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            data = {
                'format_version': self.FORMAT_VERSION,
                'architecture': self.architecture,
                'hidden_activation': 'sigmoid',
                'output_activation': 'softmax',
                'weights': [weights.tolist() for weights in self.weights],
                'biases': [biases.tolist() for biases in self.biases],
            }

            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode='w', encoding='utf-8', dir=path.parent, delete=False
                ) as file:
                    temporary_path = Path(file.name)
                    json.dump(data, file, allow_nan=False)
                os.replace(temporary_path, path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    def load_weights(self, filename):
        with Path(filename).open(encoding='utf-8') as file:
            data = json.load(file)

        if not isinstance(data, dict) or data.get('format_version') != self.FORMAT_VERSION:
            raise ValueError('Legacy or unsupported model format. Retrain with Diane v1.1.0.')
        if data.get('architecture') != self.architecture:
            raise ValueError('Model architecture does not match the network.')
        if data.get('hidden_activation') != 'sigmoid' or data.get('output_activation') != 'softmax':
            raise ValueError('Unsupported activation functions.')

        weights = data.get('weights')
        biases = data.get('biases')
        count = len(self.architecture) - 1
        if not isinstance(weights, list) or not isinstance(biases, list) or len(weights) != count or len(biases) != count:
            raise ValueError('Invalid number of model layers.')

        validated_weights = []
        validated_biases = []
        for index, (fan_in, fan_out) in enumerate(zip(self.architecture, self.architecture[1:])):
            weight = np.asarray(weights[index], dtype=np.float64)
            bias = np.asarray(biases[index], dtype=np.float64)
            if weight.shape != (fan_in, fan_out) or bias.shape != (fan_out,):
                raise ValueError(f'Invalid parameter dimensions in layer {index + 1}.')
            if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                raise ValueError(f'Non-finite parameters in layer {index + 1}.')
            validated_weights.append(weight)
            validated_biases.append(bias)

        with self._lock:
            self.weights = validated_weights
            self.biases = validated_biases
