from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

import numpy as np

from network import NeuralNetwork, compute_metrics, prepare_data
from definitions import EpochMetrics, ProgressCallback, Samples


class Trainer:
    def __init__(self, network: NeuralNetwork) -> None:
        self.network = network
        self._cancel = threading.Event()
        self._run_lock = threading.Lock()
        self.history: list[EpochMetrics] = []
        self.stopped_early = False
        self.best_epoch: int | None = None
    def clear_history(self) -> None:
        self.history = []
        self.stopped_early = False
        self.best_epoch = None
        self.cancel_training = False

    @property
    def cancel_training(self) -> bool:
        return self._cancel.is_set()
    @cancel_training.setter
    def cancel_training(self, value: bool) -> None:
        if value:
            self._cancel.set()
        else:
            self._cancel.clear()
    def train(
        self,
        training_data: Samples,
        epochs: int,
        progress_callback: ProgressCallback | None = None,
        *,
        validation_data: Samples | None = None,
        batch_size: int = 32,
        patience: int | None = None,
        min_delta: float = 0.0001,
    ) -> bool:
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
        if not np.isfinite(self.network.learning_rate) or self.network.learning_rate <= 0:
            raise ValueError('Learning rate must be positive and finite.')

        self.network.config  # Validate optimizer settings before any update.
        inputs, targets = prepare_data(training_data, self.network.architecture)
        validation = (
            prepare_data(validation_data, self.network.architecture)
            if validation_data is not None
            else None
        )
        callback = progress_callback or self.update_progress
        start = time.monotonic()
        best_loss = float('inf')
        reference_loss = float('inf')
        best_parameters = None
        stale_epochs = 0

        with self._run_lock, self.network.locked():
            base_epochs = self.network.training_metadata['epochs']
            base_recorded = self.network.training_metadata['recorded_epochs']
            self.network.training_metadata['last_run_epochs'] = 0
            self.network.training_metadata['best_epoch'] = None
            self.network.training_metadata['status'] = 'training'
            self.history = []
            self.stopped_early = False
            self.best_epoch = None
            for epoch in range(1, epochs + 1):
                if self.cancel_training:
                    self.network.training_metadata['status'] = 'cancelled'
                    return False
                order = self.network.rng.permutation(len(inputs))
                for offset in range(0, len(inputs), batch_size):
                    if self.cancel_training:
                        self.network.training_metadata['status'] = 'cancelled'
                        return False
                    indices = order[offset:offset + batch_size]
                    self.network.train_batch(inputs[indices], targets[indices])

                training = compute_metrics(self.network, inputs, targets)
                if not np.isfinite(training['loss']):
                    raise ValueError('Non-finite loss; reduce the learning rate.')
                metrics: EpochMetrics = {
                    'epoch': epoch,
                    'loss': training['loss'],
                    'accuracy': training['accuracy'],
                }
                if validation is not None:
                    result = compute_metrics(self.network, *validation)
                    metrics.update(validation_loss=result['loss'], validation_accuracy=result['accuracy'])
                    if result['loss'] < best_loss:
                        best_loss = result['loss']
                        self.best_epoch = epoch
                        best_parameters = self.network.training_snapshot()
                    if result['loss'] < reference_loss - min_delta:
                        reference_loss = result['loss']
                        stale_epochs = 0
                    else:
                        stale_epochs += 1
                    self.stopped_early = patience is not None and stale_epochs >= patience

                self.history.append(metrics)
                self.network.training_metadata.update(
                    epochs=None if base_epochs is None else base_epochs + epoch,
                    recorded_epochs=base_recorded + epoch, last_run_epochs=epoch,
                    best_epoch=self.best_epoch, accuracy=metrics['accuracy'],
                    validation_accuracy=metrics.get('validation_accuracy'),
                    updated_at=datetime.now(timezone.utc).isoformat(),
                )
                eta = (time.monotonic() - start) / epoch * (epochs - epoch)
                callback(epoch / epochs, epoch, epochs, eta, metrics.copy())
                if self.stopped_early:
                    break

            if self.cancel_training:
                self.network.training_metadata['status'] = 'cancelled'
                return False
            if best_parameters is not None:
                self.network.restore_training(best_parameters)
                best_metrics = self.history[self.best_epoch - 1]
                self.network.training_metadata.update(
                    accuracy=best_metrics['accuracy'],
                    validation_accuracy=best_metrics.get('validation_accuracy'),
                )
            self.network.training_metadata['status'] = 'early_stopped' if self.stopped_early else 'completed'
        return True

    @staticmethod
    def update_progress(progress: float, epoch: int, epochs: int, eta: float, metrics: EpochMetrics) -> None:
        print(
            f"\r{epoch}/{epochs} | Loss: {metrics['loss']:.4f}"
            f" | Accuracy: {metrics['accuracy']:.1%} | ETA: {eta:.1f}s",
            end='',
            flush=True,
        )
        if epoch == epochs:
            print()
