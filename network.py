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
        self.history = []
        self.stopped_early = False
        self.best_epoch = None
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
                self.biases.append(np.zeros(fan_out, dtype=np.float64))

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
        logits = np.asarray(logits, dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        if logits.ndim == 1:
            logits = np.atleast_2d(logits)
            expected = np.atleast_2d(expected)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        losses = np.log(np.exp(shifted).sum(axis=-1)) - np.sum(expected * shifted, axis=-1)
        return float(np.mean(losses))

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
        activations = [np.asarray(inputs, dtype=np.float64)]
        logits = None

        for index, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            logits = activations[-1] @ weights + biases
            activation = self.softmax(logits) if index == len(self.weights) - 1 else self.sigmoid(logits)
            activations.append(activation)

        return activations, logits

    def forward_details(self, inputs):
        with self._lock:
            inputs = self._validate_input(inputs)
            activations, logits = self._forward(inputs)
            probabilities = np.asarray(activations[-1], dtype=np.float64)
            prediction = int(np.argmax(probabilities))
            return {
                'input': inputs.copy(),
                'hidden_activations': [np.asarray(layer, dtype=np.float64).copy() for layer in activations[1:-1]],
                'output': probabilities.copy(),
                'logits': np.asarray(logits, dtype=np.float64).copy(),
                'prediction': prediction,
                'confidence': float(probabilities[prediction]),
            }

    def compute_output(self, inputs):
        return self.forward_details(inputs)['output']

    def predict(self, inputs):
        return self.forward_details(inputs)['prediction']

    def _gradients(self, activations, expected):
        values = [np.atleast_2d(activation) for activation in activations]
        expected = np.atleast_2d(expected)
        deltas = [None] * len(self.weights)
        deltas[-1] = values[-1] - expected

        for index in range(len(self.weights) - 2, -1, -1):
            activation = values[index + 1]
            deltas[index] = (deltas[index + 1] @ self.weights[index + 1].T) * activation * (1.0 - activation)

        weight_gradients = [values[index].T @ delta / len(expected) for index, delta in enumerate(deltas)]
        bias_gradients = [delta.mean(axis=0) for delta in deltas]
        return weight_gradients, bias_gradients

    def _prepare_data(self, data):
        samples = list(data)
        if not samples:
            raise ValueError('Dataset is empty.')
        inputs, targets = map(lambda values: np.asarray(values, dtype=np.float64), zip(*samples))
        if inputs.shape != (len(samples), self.architecture[0]) or not np.isfinite(inputs).all():
            raise ValueError('Invalid dataset inputs.')
        if (
            targets.shape != (len(samples), self.architecture[-1])
            or not np.isfinite(targets).all()
            or np.any(targets < 0)
            or not np.allclose(targets.sum(axis=1), 1.0)
        ):
            raise ValueError('Invalid dataset targets.')
        return inputs, targets

    def _metrics(self, inputs, targets):
        activations, logits = self._forward(inputs)
        probabilities = np.asarray(activations[-1], dtype=np.float64)
        predictions = probabilities.argmax(axis=1)
        expected = targets.argmax(axis=1)
        accuracy = np.mean(predictions == expected)
        return {
            'loss': self.cross_entropy(logits, targets),
            'accuracy': float(accuracy),
            'predictions': predictions,
            'expected': expected,
        }

    def evaluate(self, data, include_confusion=False):
        inputs, targets = self._prepare_data(data)
        with self._lock:
            metrics = self._metrics(inputs, targets)
        if include_confusion:
            matrix = np.zeros((self.architecture[-1], self.architecture[-1]), dtype=int)
            for expected, predicted in zip(metrics['expected'], metrics['predictions']):
                matrix[int(expected), int(predicted)] += 1
            metrics['confusion_matrix'] = matrix
        return metrics

    def train_network(
        self,
        training_data,
        epochs,
        progress_callback=None,
        *,
        validation_data=None,
        batch_size=32,
        patience=None,
        min_delta=0.0001,
    ):
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError('Epochs must be a positive integer.')
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('Batch size must be a positive integer.')
        if patience is not None and (not isinstance(patience, int) or patience <= 0):
            raise ValueError('Patience must be a positive integer or None.')
        if patience is not None and validation_data is None:
            raise ValueError('Early stopping requires validation data.')
        if not np.isfinite(min_delta) or min_delta < 0:
            raise ValueError('Minimum improvement must be non-negative and finite.')
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('Learning rate must be positive and finite.')

        inputs, targets = self._prepare_data(training_data)
        validation = self._prepare_data(validation_data) if validation_data is not None else None
        callback = progress_callback or self.update_progress
        start = time.monotonic()
        best_loss = float('inf')
        reference_loss = float('inf')
        best_parameters = None
        stale_epochs = 0

        with self._lock:
            self.history = []
            self.stopped_early = False
            self.best_epoch = None
            for epoch in range(1, epochs + 1):
                if self.cancel_training:
                    return False
                order = self.rng.permutation(len(inputs))
                for offset in range(0, len(inputs), batch_size):
                    if self.cancel_training:
                        return False
                    indices = order[offset:offset + batch_size]
                    activations, _ = self._forward(inputs[indices])
                    weight_gradients, bias_gradients = self._gradients(activations, targets[indices])
                    for index in range(len(self.weights)):
                        self.weights[index] -= self.learning_rate * weight_gradients[index]
                        self.biases[index] -= self.learning_rate * bias_gradients[index]

                training = self._metrics(inputs, targets)
                metrics = {'epoch': epoch, 'loss': training['loss'], 'accuracy': training['accuracy']}
                if validation is not None:
                    result = self._metrics(*validation)
                    metrics.update(validation_loss=result['loss'], validation_accuracy=result['accuracy'])
                    if result['loss'] < best_loss:
                        best_loss = result['loss']
                        self.best_epoch = epoch
                        best_parameters = ([weight.copy() for weight in self.weights], [bias.copy() for bias in self.biases])
                    if result['loss'] < reference_loss - min_delta:
                        reference_loss = result['loss']
                        stale_epochs = 0
                    else:
                        stale_epochs += 1
                    self.stopped_early = patience is not None and stale_epochs >= patience

                self.history.append(metrics)
                eta = (time.monotonic() - start) / epoch * (epochs - epoch)
                callback(epoch / epochs, epoch, epochs, eta, metrics.copy())
                if self.stopped_early:
                    break

            if self.cancel_training:
                return False
            if best_parameters is not None:
                self.weights, self.biases = best_parameters
        return True

    @staticmethod
    def update_progress(progress, epoch, epochs, eta, metrics):
        print(
            f"\r{epoch}/{epochs} | Loss: {metrics['loss']:.4f} | Accuracy: {metrics['accuracy']:.1%} | ETA: {eta:.1f}s",
            end='',
            flush=True,
        )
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
                'learning_rate': self.learning_rate,
                'weights': [weight.tolist() for weight in self.weights],
                'biases': [bias.tolist() for bias in self.biases],
            }
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    'w',
                    dir=path.parent,
                    prefix=f'.{path.stem}_',
                    suffix=path.suffix,
                    delete=False,
                    encoding='utf-8',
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
