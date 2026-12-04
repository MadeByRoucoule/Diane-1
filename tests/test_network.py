import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from network import NeuralNetwork


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.model = NeuralNetwork([3, 4, 2], seed=42)
        self.inputs = np.array([0.2, 0.5, 0.8])
        self.target = np.array([1.0, 0.0])

    def test_parameter_shapes(self):
        self.assertEqual([weight.shape for weight in self.model.weights], [(3, 4), (4, 2)])
        self.assertEqual([bias.shape for bias in self.model.biases], [(4,), (2,)])
        self.assertTrue(all(np.all(bias == 0) for bias in self.model.biases))

    def test_softmax(self):
        output = self.model.softmax(np.array([1000.0, 1001.0]))
        self.assertTrue(np.isfinite(output).all())
        self.assertAlmostEqual(output.sum(), 1.0)
        self.assertGreater(output[1], output[0])

    def test_gradients(self):
        activations, _ = self.model._forward(self.inputs)
        weight_gradients, bias_gradients = self.model._gradients(activations, self.target)
        epsilon = 1e-5
        for parameters, gradients in ((self.model.weights, weight_gradients), (self.model.biases, bias_gradients)):
            for parameter, gradient in zip(parameters, gradients):
                for index in np.ndindex(parameter.shape):
                    original = parameter[index]
                    parameter[index] = original + epsilon
                    plus = self.model.cross_entropy(self.model._forward(self.inputs)[1], self.target)
                    parameter[index] = original - epsilon
                    minus = self.model.cross_entropy(self.model._forward(self.inputs)[1], self.target)
                    parameter[index] = original
                    self.assertAlmostEqual(gradient[index], (plus - minus) / (2 * epsilon), places=6)

    def test_training_reduces_loss(self):
        before = self.model.compute_output(self.inputs)[0]
        completed = self.model.train_network([(self.inputs, self.target)], 200, lambda *args: None)
        after = self.model.compute_output(self.inputs)[0]
        self.assertTrue(completed)
        self.assertGreater(after, before)
        self.assertGreater(after, 0.95)

    def test_cancellation(self):
        self.model.cancel_training = True
        before = self.model.compute_output(self.inputs)
        self.assertFalse(self.model.train_network([(self.inputs, self.target)], 10, lambda *args: None))
        np.testing.assert_array_equal(before, self.model.compute_output(self.inputs))

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.json'
            self.model.save_weights(path)
            restored = NeuralNetwork([3, 4, 2], seed=7)
            restored.load_weights(path)
            np.testing.assert_allclose(restored.compute_output(self.inputs), self.model.compute_output(self.inputs))

    def test_invalid_model_preserves_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.json'
            self.model.save_weights(path)
            data = json.loads(path.read_text())
            data['biases'][1] = [0.0]
            path.write_text(json.dumps(data))
            before = self.model.compute_output(self.inputs)
            with self.assertRaises(ValueError):
                self.model.load_weights(path)
            np.testing.assert_array_equal(before, self.model.compute_output(self.inputs))

    def test_legacy_model_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'old.json'
            path.write_text('[]')
            with self.assertRaises(ValueError):
                self.model.load_weights(path)

    def test_batch_gradients_match_sample_mean(self):
        inputs = np.array([self.inputs, self.inputs * 0.5, self.inputs * 0.2])
        targets = np.array([self.target, self.target[::-1], self.target])
        batch = self.model._gradients(self.model._forward(inputs)[0], targets)
        individual = [self.model._gradients(self.model._forward(sample)[0], expected) for sample, expected in zip(inputs, targets)]
        for group, gradients in enumerate(batch):
            for layer, gradient in enumerate(gradients):
                np.testing.assert_allclose(gradient, np.mean([item[group][layer] for item in individual], axis=0))

    def test_early_stopping_restores_best_parameters(self):
        data = [(self.inputs, self.target)]
        validation = [(self.inputs, self.target[::-1])]
        self.assertTrue(self.model.train_network(data, 20, lambda *args: None, validation_data=validation, patience=2))
        self.assertTrue(self.model.stopped_early)
        self.assertEqual(self.model.best_epoch, 1)
        self.assertEqual(len(self.model.history), 3)
        self.assertAlmostEqual(self.model.evaluate(validation)['loss'], self.model.history[0]['validation_loss'])

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            self.model.train_network([(self.inputs, self.target)], 1, batch_size=0)

    def test_evaluate(self):
        metrics = self.model.evaluate([(self.inputs, self.target)], include_confusion=True)
        self.assertGreater(metrics['loss'], 0)
        self.assertIn(metrics['accuracy'], (0.0, 1.0))
        self.assertEqual(metrics['confusion_matrix'].shape, (2, 2))

    def test_reproducible_training(self):
        other = NeuralNetwork([3, 4, 2], seed=42)
        samples = [(self.inputs, self.target), (self.inputs * 0.5, self.target[::-1])]
        for model in (self.model, other):
            model.train_network(samples, 5, lambda *args: None, batch_size=1)
        np.testing.assert_array_equal(self.model.compute_output(self.inputs), other.compute_output(self.inputs))

    def test_dataset_missing_class_preserves_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.json'
            path.write_text(json.dumps({'1': [[0.2, 0.3, 0.4]]}))
            samples, input_dim, classes = self.model.load_training_data(path)
            self.assertEqual((input_dim, classes), (3, 2))
            np.testing.assert_array_equal(samples[0][1], [0, 1])

    def test_invalid_epochs(self):
        with self.assertRaises(ValueError):
            self.model.train_network([(self.inputs, self.target)], 0)

    def test_forward_details(self):
        details = self.model.forward_details(self.inputs)
        self.assertEqual(details['input'].shape, (3,))
        self.assertEqual(len(details['hidden_activations']), 1)
        self.assertEqual(details['output'].shape, (2,))
        self.assertIn(details['prediction'], (0, 1))


if __name__ == '__main__':
    unittest.main()
