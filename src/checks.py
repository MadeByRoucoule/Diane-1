"""Run the NumPy engine and terminal regression checks: python -B src/checks.py."""
from __future__ import annotations
import asyncio
import gzip
import hashlib
import io
import struct
from threading import Event
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth
from architecture import ACTIVATIONS, INITIALIZATIONS, OPTIMIZERS, NetworkConfig
from application import Laboratory
from dataset import DigitsDataset, ImageDataset, DATASETS, IDX_FILES, read_idx, load_idx_dataset, load_image_folder, preprocess_image, download_dataset
from drawing import DrawingCanvas
from PIL import Image
from prompt_toolkit.data_structures import Point
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType, MouseButton
from network import prepare_data
from definitions import VERSION
from network import ModelStore, NeuralNetwork
from tui import DianeTUI

class ConfigChecks(unittest.TestCase):

    def test_round_trip(self) -> None:
        config = NetworkConfig.create([64, 32, 16, 10], activations=['relu', 'tanh', 'softmax'], initialization='auto', optimizer='adam')
        self.assertEqual(config, NetworkConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
        self.assertEqual(config.parameter_count, 2778)
        self.assertEqual(VERSION, '1.6.0')

    def test_invalid_configurations(self) -> None:
        config = NetworkConfig()
        for change in ({'architecture': (64,)}, {'architecture': (64, 0, 10)}, {'architecture': (64, True, 10)}, {'architecture': (64, 1.5, 10)}, {'architecture': (64, 1025, 10)}, {'architecture': (64,) + (8,) * 9 + (10,)}, {'activations': ('relu', 'sigmoid')}, {'activations': ('bad', 'softmax')}, {'activations': ('softmax',)}, {'initializations': ('bad', 'auto')}, {'initializations': ('auto',)}, {'optimizer': 'unknown'}, {'learning_rate': 0}, {'learning_rate': float('nan')}, {'epsilon': -1}, {'momentum': 1}, {'beta1': -0.1}, {'beta2': float('inf')}, {'seed': -1}, {'seed': 2 ** 32}, {'seed': True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(config, **change)
        with self.assertRaises(ValueError):
            NetworkConfig.create([64, 1024, 1024, 1024, 10])

    def test_invalid_documents(self) -> None:
        for data in (None, {}, {'architecture': '64,10'}, {**NetworkConfig().to_dict(), 'surprise': True}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                NetworkConfig.from_dict(data)

class EngineChecks(unittest.TestCase):

    def test_initializers_shapes_and_reproducibility(self) -> None:
        for initialization in INITIALIZATIONS:
            with self.subTest(initialization=initialization):
                one = NeuralNetwork([3, 5, 4, 2], seed=27, initialization=initialization, activations='relu')
                two = NeuralNetwork.from_config(one.config)
                self.assertEqual([x.shape for x in one.weights], [(3, 5), (5, 4), (4, 2)])
                for a, b in zip(one.weights, two.weights):
                    np.testing.assert_array_equal(a, b)
                    self.assertTrue(np.isfinite(a).all())
                self.assertTrue(all((not np.any(b) for b in one.biases)))
        auto = NeuralNetwork([3, 5, 2], seed=42, activations='relu', initialization='auto')
        explicit = NeuralNetwork([3, 5, 2], seed=42, activations='relu', initialization=['he_normal', 'xavier_uniform'])
        for a, b in zip(auto.weights, explicit.weights):
            np.testing.assert_array_equal(a, b)

    def test_initializer_statistics(self) -> None:
        for name, variance in [('xavier_uniform', 2 / 320), ('xavier_normal', 2 / 320), ('he_uniform', 2 / 128), ('he_normal', 2 / 128), ('normal', 0.0001)]:
            with self.subTest(name=name):
                weights = NeuralNetwork([128, 192, 2], seed=43, initialization=name).weights[0]
                self.assertAlmostEqual(float(weights.var()) / variance, 1, delta=0.06)

    def test_all_activation_gradients_numerically(self) -> None:
        for name in ACTIVATIONS:
            with self.subTest(activation=name):
                net = NeuralNetwork([3, 4, 3, 2], seed=67, activations=name)
                x = np.array([[0.2, 0.7, -0.4], [-0.3, 0.1, 0.8]])
                targets = np.eye(2)
                gradients = net._gradients(net._forward(x)[0], targets)
                for params, analytic in ((net.weights, gradients[0]), (net.biases, gradients[1])):
                    for parameter, gradient in zip(params, analytic):
                        for index in np.ndindex(parameter.shape):
                            original = parameter[index]
                            parameter[index] = original + 1e-06
                            plus = net.cross_entropy(net._forward(x)[1], targets)
                            parameter[index] = original - 1e-06
                            minus = net.cross_entropy(net._forward(x)[1], targets)
                            parameter[index] = original
                            self.assertAlmostEqual(float(gradient[index]), (plus - minus) / 2e-06, delta=2e-06)

    def test_direct_classifier_and_extreme_logits(self) -> None:
        net = NeuralNetwork([3, 2], seed=42)
        self.assertEqual(net.forward_details([1, 2, 3])['hidden_activations'], [])
        output = net.softmax(np.array([10000.0, -10000.0]))
        np.testing.assert_array_equal(output, [1, 0])
        self.assertEqual(net.cross_entropy([10000, -10000], [0, 1]), 20000)
        with self.assertRaises(ValueError):
            net.compute_output([float('nan'), 1, 2])

    def test_optimizer_updates_against_scalar_reference(self) -> None:
        for optimizer in OPTIMIZERS:
            with self.subTest(optimizer=optimizer):
                net = NeuralNetwork([1, 2], 0.05, 42, optimizer=optimizer, beta2=0.95)
                net.weights = [np.array([[0.2, -0.1]])]
                net.biases = [np.array([0.01, -0.02])]
                net.reset_optimizer()
                values = np.array([0.2, -0.1, 0.01, -0.02])
                first, second = (np.zeros(4), np.zeros(4))
                for step in (1, 2, 3):
                    logits = 2 * values[:2] + values[2:]
                    probabilities = np.exp(logits - max(logits))
                    probabilities /= probabilities.sum()
                    error = probabilities - [0, 1]
                    gradient = np.r_[2 * error, error]
                    for i, g in enumerate(gradient):
                        if optimizer == 'sgd':
                            update = g
                        elif optimizer == 'momentum':
                            first[i] = 0.9 * first[i] + g
                            update = first[i]
                        elif optimizer == 'rmsprop':
                            second[i] = 0.95 * second[i] + 0.05 * g * g
                            update = g / (np.sqrt(second[i]) + 1e-08)
                        else:
                            first[i] = 0.9 * first[i] + 0.1 * g
                            second[i] = 0.95 * second[i] + 0.05 * g * g
                            update = first[i] / (1 - 0.9 ** step) / (np.sqrt(second[i] / (1 - 0.95 ** step)) + 1e-08)
                        values[i] -= 0.05 * update
                    net.train_batch(np.array([[2.0]]), np.array([[0.0, 1.0]]))
                    np.testing.assert_allclose(np.r_[net.weights[0].ravel(), net.biases[0]], values, atol=1e-14)

    def test_all_optimizers_learn(self) -> None:
        inputs = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.9], [0.8, 0.1]])
        targets = np.eye(2)[[0, 1, 0, 1]]
        samples = list(zip(inputs, targets))
        for optimizer in OPTIMIZERS:
            with self.subTest(optimizer=optimizer):
                net = NeuralNetwork([2, 8, 4, 2], 0.05, 18, activations='tanh', optimizer=optimizer)
                before = net.evaluate(samples)['loss']
                self.assertTrue(net.train_network(samples, 25, lambda *args: None, batch_size=4))
                self.assertLess(net.evaluate(samples)['loss'], before)

    def test_cancellation_and_retry(self) -> None:
        net = NeuralNetwork([2, 3, 2], seed=4, optimizer='adam')
        samples = [(np.array([0.2, 0.7]), np.array([0.0, 1.0]))]

        def cancel(*args):
            net.cancel_training = True
        self.assertFalse(net.train_network(samples, 10, cancel))
        self.assertEqual(len(net.history), 1)
        net.cancel_training = False
        self.assertTrue(net.train_network(samples, 2, lambda *args: None))

    def test_early_stopping_restores_optimizer_and_rng(self) -> None:
        net = NeuralNetwork([2, 3, 2], 0.01, 42, optimizer='adam')
        samples = [(np.array([0.2, 0.7]), np.array([1.0, 0.0]))]
        validation = [(samples[0][0], np.array([0.0, 1.0]))]
        states = []
        self.assertTrue(net.train_network(samples, 20, lambda *args: states.append(net.training_snapshot()), validation_data=validation, patience=2))
        self.assertTrue(net.stopped_early)
        best = states[net.best_epoch - 1]
        self.assertEqual(net._step, best['step'])
        self.assertEqual(net.rng.bit_generator.state, best['rng'])
        for actual, expected in zip(net._first, best['first']):
            np.testing.assert_array_equal(actual, expected)

    def test_nonfinite_update_preserves_all_parameters(self) -> None:
        net = NeuralNetwork([2, 3, 2], seed=42)
        before = net.snapshot()
        with patch.object(net, '_gradients', return_value=([np.full_like(w, np.nan) for w in net.weights], [np.zeros_like(b) for b in net.biases])):
            with self.assertRaises(ValueError):
                net.train_batch(np.ones((1, 2)), np.eye(2)[:1])
        for actual, expected in zip(net.weights + net.biases, before[0] + before[1]):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(net._step, 0)

class StorageChecks(unittest.TestCase):

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'model.json'
        self.net = NeuralNetwork([3, 5, 4, 2], 0.01, 42, activations=['relu', 'tanh', 'softmax'], initialization='auto', optimizer='adam')
        self.inputs = np.array([[0.1, 0.7, 0.3]])
        self.targets = np.array([[1.0, 0.0]])
        self.net.train_batch(self.inputs, self.targets)
        self.net.save_weights(self.path)

    def test_roundtrip_and_exact_resume(self) -> None:
        other = NeuralNetwork([3, 2])
        other.load_weights(self.path)
        self.assertEqual(other.config, self.net.config)
        self.assertEqual(other._step, self.net._step)
        np.testing.assert_array_equal(other.compute_output(self.inputs[0]), self.net.compute_output(self.inputs[0]))
        for _ in range(3):
            self.net.train_batch(self.inputs, self.targets)
            other.train_batch(self.inputs, self.targets)
        for a, b in zip(self.net.weights + self.net.biases, other.weights + other.biases):
            np.testing.assert_array_equal(a, b)

    def test_corrupted_documents_leave_live_model_unchanged(self) -> None:
        original = json.loads(self.path.read_text())
        for kind in ('activation', 'shape', 'nan', 'optimizer', 'moments', 'step', 'rng', 'version'):
            data = json.loads(json.dumps(original))
            if kind == 'activation':
                data['config']['activations'][0] = 'bad'
            if kind == 'shape':
                data['weights'][0] = [[0]]
            if kind == 'nan':
                data['biases'][0][0] = float('nan')
            if kind == 'optimizer':
                data['config']['optimizer'] = 'bad'
            if kind == 'moments':
                data['optimizer_state']['second'][0][0][0] = -1
            if kind == 'step':
                data['optimizer_state']['step'] = -1
            if kind == 'rng':
                data['rng_state'] = {}
            if kind == 'version':
                data['format_version'] = 999
            self.path.write_text(json.dumps(data))
            before = self.net.training_snapshot()
            config = self.net.config
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.net.load_weights(self.path)
            self.assertEqual(config, self.net.config)
            self.assertEqual(before['step'], self.net._step)
            for a, b in zip(self.net.weights, before['parameters'][0]):
                np.testing.assert_array_equal(a, b)

    def test_atomic_save_failure(self) -> None:
        original = self.path.read_bytes()
        with patch('network.os.replace', side_effect=OSError('simulated failure')):
            with self.assertRaises(OSError):
                self.net.save_weights(self.path)
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_version_two_compatibility(self) -> None:
        old = NeuralNetwork([3, 4, 2], 0.3, 5)
        self.path.write_text(json.dumps({'format_version': 2, 'architecture': old.architecture, 'hidden_activation': 'sigmoid', 'output_activation': 'softmax', 'learning_rate': 0.3, 'weights': [a.tolist() for a in old.weights], 'biases': [a.tolist() for a in old.biases]}))
        self.net.load_weights(self.path)
        self.assertEqual(self.net.architecture, [3, 4, 2])
        self.assertEqual(self.net.optimizer, 'sgd')
        np.testing.assert_array_equal(self.net.compute_output([0.1, 0.7, 0.3]), old.compute_output([0.1, 0.7, 0.3]))

class SizedOutput(DummyOutput):
    width = 80
    height = 24

    def get_size(self) -> Size:
        return Size(rows=self.height, columns=self.width)

class InterfaceChecks(unittest.IsolatedAsyncioTestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = DigitsDataset()

    def make_ui(self, root, terminal_input, output=None):
        return DianeTUI(NeuralNetwork([64, 16, 10], 0.5, 42), self.dataset, root, input=terminal_input, output=output or SizedOutput())

    def test_editor_apply_discard_reorder_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp)
            before = ui.network.snapshot()
            ui.add_layer()
            self.assertEqual(ui.network.architecture, [64, 16, 10])
            ui.start_edit('arch_neurons')
            ui.edit_text = '32'
            ui.finish_edit()
            ui.reorder_layer(1)
            self.assertEqual(ui.draft['architecture'], [64, 16, 32, 10])
            ui.start_edit('arch_neurons')
            ui.edit_text = '0'
            ui.finish_edit()
            self.assertIsNotNone(ui.editing)
            self.assertEqual(ui.draft['architecture'], [64, 16, 32, 10])
            ui.editing = None
            ui.cycle_architecture('optimizer', OPTIMIZERS)
            ui.apply_architecture()
            self.assertTrue(ui.confirm_architecture)
            np.testing.assert_array_equal(before[0][0], ui.network.weights[0])
            ui.apply_architecture()
            self.assertEqual(ui.network.architecture, [64, 16, 32, 10])
            self.assertEqual(ui.network.optimizer, 'momentum')
            self.assertIsNone(ui.evaluation)
            self.assertEqual(ui.history, [])
            self.assertEqual(ui.settings['rate'], 0.01)
            ui.remove_layer()
            ui.discard_draft()
            self.assertEqual(ui.draft['architecture'], [64, 16, 32, 10])

    def test_editor_locked_during_training(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp)
            before = json.dumps(ui.draft)
            ui.training = True
            ui.add_layer()
            ui.remove_layer()
            ui.reorder_layer(1)
            ui.cycle_architecture('optimizer', OPTIMIZERS)
            ui.toggle_seed()
            ui.apply_architecture()
            ui.discard_draft()
            self.assertEqual(before, json.dumps(ui.draft))
            self.assertEqual(ui.network.architecture, [64, 16, 10])

    def test_no_hidden_and_deep_probes_use_real_signals(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            lab = Laboratory(NeuralNetwork([64, 10]), self.dataset, root)
            for sizes in ([64, 10], [64, 4, 7, 3, 10]):
                lab.configure(NetworkConfig.create(sizes, seed=2, activations='tanh'))
                sample = lab.probe('test', 0)
                self.assertEqual([len(a) for a in sample['layer_values']], sizes)
                for layer, edges in enumerate(sample['connections']):
                    for source, target, signal in edges:
                        self.assertAlmostEqual(signal, sample['layer_values'][layer][source] * lab.network.weights[layer][source, target])
                self.assertEqual(len(sample['connections']), len(sizes) - 1)
            with self.assertRaises(ValueError):
                lab.configure(NetworkConfig.create([3, 4, 2]))
            self.assertEqual(lab.network.architecture, [64, 4, 7, 3, 10])

    def test_saved_models_rebuild_the_editor(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp)
            ui.laboratory.configure(NetworkConfig.create([64, 5, 8, 10], 0.002, 2, optimizer='adam', activations='tanh'))
            name = ui.write_model()
            ui.laboratory.configure(NetworkConfig.create([64, 10]))
            ui.load_model(ui.models_dir / name)
            self.assertEqual(ui.draft['architecture'], [64, 5, 8, 10])
            self.assertEqual(ui.draft['optimizer'], 'adam')
            self.assertEqual(ui.settings['rate'], 0.002)

    def test_pages_fit_and_all_layers_visible(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            output = SizedOutput()
            ui = self.make_ui(root, inp, output)
            for sizes in ([64, 10], [64, 1, 10], [64, 32, 16, 10], [64] + [4] * 8 + [10]):
                ui.laboratory.configure(NetworkConfig.create(sizes, seed=42, activations='relu'))
                ui.sync_draft()
                ui.inspect_sample()
                for width, height in ((80, 24), (100, 28), (120, 30), (160, 40)):
                    output.width, output.height = (width, height)
                    for page in ui.PAGES[:-1]:
                        ui.page = page
                        ui.build_page()
                        with self.subTest(sizes=sizes, width=width, page=page):
                            self.assertLessEqual(len(ui.main_rows), height - 6)
                            if page == 'Network':
                                flat = ''.join((fragment[1] for row in ui.main_rows for fragment in row))
                                self.assertIn('DIGIT', flat)
                                self.assertIn('OUT', flat)
                                for hidden in range(1, len(sizes) - 1):
                                    self.assertIn(f'H{hidden}', flat)
                                pixels = [fragment for row in ui.main_rows for fragment in row if fragment[0].startswith('bg:#')]
                                self.assertEqual(len(pixels), 64)
                            self.assertTrue(all((sum((get_cwidth(f[1].rstrip('\n')) for f in row)) <= width - 20 for row in ui.main_rows)))
                ui.page = 'Network'
                ui.build_page()
                flat = ''.join((f[1] for row in ui.main_rows for f in row))
                self.assertIn('OUT', flat)
                self.assertIn('DIGIT', flat)
                for hidden in range(1, len(sizes) - 1):
                    self.assertIn(f'H{hidden}', flat)
            ui.network.optimizer = 'adam'
            ui.sync_draft()
            output.width, output.height = (80, 24)
            ui.page = 'Architecture'
            ui.build_page()
            self.assertLessEqual(len(ui.main_rows), 18)

    def test_model_selection_preview_rename_and_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp)
            ui.trainer.train(ui.dataset.training, 2, lambda *args: None, validation_data=ui.dataset.validation)
            first = ui.models_dir / ui.write_model()
            original = first.read_bytes()
            second_network = NeuralNetwork([64, 5, 3, 10], 0.002, 42, optimizer='adam')
            second = ui.models_dir / 'Other model.json'
            second_network.save_weights(second)
            ui.select_model(second)
            self.assertEqual(ui.network.architecture, [64, 16, 10])
            self.assertEqual(ui.model_name, first.name)
            ui.page = 'Models'
            ui.build_page()
            flat = ''.join((fragment[1] for row in ui.main_rows for fragment in row))
            self.assertIn('64 -> 5 -> 3 -> 10', flat)
            self.assertIn('Epochs: 0', flat)
            ui.select_model(first)
            ui.start_edit('model_name')
            ui.edit_text = 'Mon meilleur modele'
            ui.finish_edit()
            renamed = ui.models_dir / 'Mon meilleur modele.json'
            self.assertEqual(ui.selected_model, renamed)
            self.assertEqual(ui.model_name, renamed.name)
            self.assertFalse(first.exists())
            self.assertEqual(renamed.read_bytes(), original)
            info = ui.laboratory.model_info(renamed)
            self.assertEqual(info['name'], renamed.name)
            self.assertEqual(info['size'], len(original))
            self.assertEqual(info['training']['epochs'], 2)
            ui.build_page()
            flat = ''.join((fragment[1] for row in ui.main_rows for fragment in row))
            self.assertIn('Epochs: 2', flat)
            self.assertIn('Size:', flat)
            self.assertIn('Saved:', flat)
            for i in range(24):
                ui.network.save_weights(ui.models_dir / f'model-{i:02}.json')
            ui.build_page()
            self.assertLessEqual(len(ui.main_rows), 18)
            ui.change_model_page(1, 3)
            ui.build_page()
            self.assertLessEqual(len(ui.main_rows), 18)
            self.assertTrue(all((row < 18 for row in ui.action_rows)))

    def test_rename_rejects_bad_paths_and_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            lab = Laboratory(NeuralNetwork([64, 16, 10]), self.dataset, root)
            source = lab.models_dir / lab.save_model()
            original = source.read_bytes()
            other = lab.models_dir / 'existing.json'
            other.write_text('leave me alone')
            for name in ('', '../escape', '..', '.hidden', 'a/b', 'a\\b', 'a:b', 'NUL', 'COM1.extra', 'bad?', 'bad.', 'existing', 'EXISTING.JSON', 'x' * 101):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    lab.rename_model(source, name)
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(other.read_text(), 'leave me alone')
            with self.assertRaises(ValueError):
                lab.rename_model(Path(root) / 'outside.json', 'test')
            renamed = lab.rename_model(source, 'Essai avec espaces.json')
            self.assertEqual(renamed.name, 'Essai avec espaces.json')
            self.assertEqual(renamed.read_bytes(), original)

    def test_model_info_cache_refreshes_after_save(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            lab = Laboratory(NeuralNetwork([64, 16, 10]), self.dataset, root)
            path = lab.models_dir / lab.save_model()
            with patch('application.ModelStore.describe', wraps=ModelStore.describe) as describe:
                self.assertEqual(lab.model_info(path)['training']['epochs'], 0)
                lab.model_info(path)
                self.assertEqual(describe.call_count, 1)
                lab.trainer.train(lab.dataset.training, 2, lambda *args: None)
                lab.network.save_weights(path)
                self.assertEqual(lab.model_info(path)['training']['epochs'], 2)
                self.assertEqual(describe.call_count, 2)

    def test_unknown_legacy_epochs_remain_honest_after_training(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            lab = Laboratory(NeuralNetwork([64, 16, 10]), self.dataset, root)
            path = lab.models_dir / lab.save_model()
            document = json.loads(path.read_text())
            del document['training']
            del document['saved_at']
            path.write_text(json.dumps(document))
            info = lab.model_info(path)
            self.assertIsNone(info['training']['epochs'])
            self.assertIsNotNone(info['saved_at'].tzinfo)
            lab.load_model(path)
            lab.trainer.train(lab.dataset.training, 2, lambda *args: None)
            saved = lab.models_dir / lab.save_model()
            info = lab.model_info(saved)
            self.assertIsNone(info['training']['epochs'])
            self.assertEqual(info['training']['recorded_epochs'], 2)
            lab.network.setup_network()
            self.assertEqual(lab.network.training_metadata['epochs'], 0)

    def test_training_epoch_metadata_survives_resume_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            lab = Laboratory(NeuralNetwork([64, 16, 10], seed=42), self.dataset, root)
            lab.trainer.train(lab.dataset.training, 3, lambda *args: None, validation_data=lab.dataset.validation)
            path = lab.models_dir / lab.save_model()
            info = lab.model_info(path)
            self.assertEqual(info['training']['epochs'], 3)
            self.assertEqual(info['training']['last_run_epochs'], 3)
            lab.reset()
            self.assertEqual(lab.network.training_metadata['epochs'], 0)
            lab.load_model(path)
            self.assertEqual(lab.network.training_metadata['epochs'], 3)
            lab.trainer.train(lab.dataset.training, 2, lambda *args: None)
            self.assertEqual(lab.network.training_metadata['epochs'], 5)
            self.assertEqual(lab.network.training_metadata['last_run_epochs'], 2)
            lab.configure(NetworkConfig.create([64, 10]))
            self.assertEqual(lab.network.training_metadata['epochs'], 0)

    async def test_keyboard_rename_text_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp)
            old = ui.models_dir / ui.write_model()
            task = asyncio.create_task(ui.app.run_async())
            try:
                await asyncio.sleep(0.1)
                ui.open_page('Models')
                ui.start_edit('model_name')
                inp.send_text('\x01My best model\r')
                await asyncio.sleep(0.1)
                self.assertEqual(ui.selected_model.name, 'My best model.json')
                self.assertFalse(old.exists())
                ui.start_edit('model_name')
                inp.send_text('\x01Do not rename\x1b')
                await asyncio.sleep(0.65)
                self.assertEqual(ui.selected_model.name, 'My best model.json')
                self.assertIsNone(ui.editing)
            finally:
                ui.app.exit()
                await task

    async def test_keyboard_editor_and_background_training(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp)
            task = asyncio.create_task(ui.app.run_async())
            try:
                await asyncio.sleep(0.1)
                inp.send_text('\x1b[B\r')
                await asyncio.sleep(0.1)
                self.assertEqual(ui.page, 'Architecture')
                ui.start_edit('arch_neurons')
                inp.send_text('\x7f\x7f32\r')
                await asyncio.sleep(0.1)
                self.assertEqual(ui.draft['architecture'], [64, 32, 10])
                ui.apply_architecture()
                ui.apply_architecture()
                ui.settings.update(epochs=3, autosave=True)
                ui.start_training()
                await asyncio.to_thread(ui.worker.join, 15)
                self.assertFalse(ui.training)
                self.assertEqual(len(ui.history), 3)
                self.assertEqual(len(ui.model_files()), 1)
                self.assertIn('complete', ui.status)
            finally:
                ui.app.exit()
                await task

    def test_digits_learning_quality(self) -> None:
        net = NeuralNetwork([64, 32, 16, 10], 0.01, 42, activations='relu', initialization='auto', optimizer='adam')
        net.train_network(self.dataset.training, 6, lambda *args: None, validation_data=self.dataset.validation)
        self.assertGreater(net.evaluate(self.dataset.testing)['accuracy'], 0.88)

def make_idx_files(folder: Path) -> dict[str, bytes]:
    rng = np.random.default_rng(42)
    arrays = [rng.integers(0, 256, (100, 28, 28), dtype=np.uint8), np.tile(np.arange(10, dtype=np.uint8), 10), rng.integers(0, 256, (20, 28, 28), dtype=np.uint8), np.tile(np.arange(10, dtype=np.uint8), 2)]
    archives = {}
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in zip(IDX_FILES, arrays):
        payload = bytes([0, 0, 8, array.ndim]) + struct.pack('>' + 'I' * array.ndim, *array.shape) + array.tobytes()
        archives[name] = gzip.compress(payload, mtime=0)
        (folder / name).write_bytes(archives[name])
    return archives

def make_custom_folder(folder: Path, classes: int=2) -> None:
    for label in range(classes):
        directory = folder / f'Class {label}'
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(3):
            image = np.full((18, 30, 3), 255, dtype=np.uint8)
            image[3:15, 5 + index:15 + index] = label * 50
            Image.fromarray(image).save(directory / f'image-{index}.png')

class DatasetChecks(unittest.TestCase):

    def test_digits_splits_and_array_backed_views(self) -> None:
        data = DigitsDataset()
        self.assertEqual(data.summary(), {'total': 1797, 'train': 1167, 'validation': 270, 'test': 360})
        self.assertTrue(np.shares_memory(data.images, data.inputs))
        inputs, targets = prepare_data(data.training, [64, 16, 10])
        self.assertEqual(inputs.dtype, np.float32)
        self.assertEqual(targets.shape, (1167, 10))
        self.assertEqual(data.sample('test', 0)['image'].shape, (8, 8))

    def test_idx_official_test_split_and_fashion_labels(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            make_idx_files(folder)
            for key in ('mnist', 'fashion-mnist'):
                data = load_idx_dataset(folder, key)
                self.assertEqual(data.summary(), {'total': 120, 'train': 90, 'validation': 10, 'test': 20})
                self.assertEqual(data.input_dim, 784)
                self.assertEqual(data.image_shape, (28, 28))
                self.assertTrue(np.all(data.test_indices >= 100))
                self.assertTrue(np.all(data.train_indices < 100))
                self.assertTrue(np.all(data.validation_indices < 100))
                self.assertEqual(set(data.train_indices) & set(data.validation_indices), set())
                if key == 'fashion-mnist':
                    self.assertEqual(data.class_names[9], 'Ankle boot')
            path = folder / IDX_FILES[0]
            path.with_suffix('').write_bytes(gzip.decompress(path.read_bytes()))
            path.unlink()
            self.assertEqual(load_idx_dataset(folder).input_dim, 784)

    def test_invalid_idx_and_mismatched_labels(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / 'bad.idx'
            for payload in (b'', b'bad!', bytes([0, 0, 8, 3]) + struct.pack('>III', 100, 28, 28) + b'a', bytes([0, 0, 8, 3]) + struct.pack('>III', 100, 999, 28)):
                path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    read_idx(path)
            make_idx_files(folder)
            (folder / IDX_FILES[1]).write_bytes(gzip.compress(bytes([0, 0, 8, 1]) + struct.pack('>I', 1) + b'0'))
            with self.assertRaises(ValueError):
                load_idx_dataset(folder)

    def test_custom_folder_preprocessing_and_split_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            make_custom_folder(folder, 3)
            data = load_image_folder(folder, (12, 20))
            self.assertEqual(data.image_shape, (12, 20))
            self.assertEqual(data.input_dim, 240)
            self.assertEqual(data.class_names, ('Class 0', 'Class 1', 'Class 2'))
            for key in ('train', 'validation', 'test'):
                indices = data.splits[key]
                self.assertEqual(set(data.labels[indices]), {0, 1, 2})
                self.assertEqual(len(indices), 3)
            self.assertGreater(float(data.images.max()), 0.5)
            self.assertEqual(float(data.images[:, 0].max()), 0)
            Image.new('RGBA', (10, 10), (0, 0, 0, 0)).save(folder / 'transparent.png')
            image = preprocess_image(folder / 'transparent.png', (28, 28))
            self.assertEqual(image.shape, (28, 28))
            self.assertEqual(float(image.max()), 0)
            Image.new('L', (10, 10), 255).save(folder / 'white.png')
            self.assertEqual(float(preprocess_image(folder / 'white.png', (8, 8), 'off').max()), 1)
            self.assertEqual(float(preprocess_image(folder / 'white.png', (8, 8), 'auto').max()), 0)

    def test_custom_folder_errors_are_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            make_custom_folder(folder)
            (folder / 'Class 0' / 'image-0.png').unlink()
            with self.assertRaisesRegex(ValueError, 'at least 3'):
                load_image_folder(folder)
            (folder / 'Class 0' / 'image-0.png').write_text('not an image')
            with self.assertRaisesRegex(ValueError, 'Cannot decode'):
                load_image_folder(folder)

    def test_download_checksums_cache_and_failure_cleanup_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            archives = make_idx_files(folder / 'fixtures')
            definition = {'name': 'MNIST', 'url': 'https://example.invalid/', 'md5': tuple((hashlib.md5(archives[name]).hexdigest() for name in IDX_FILES))}

            def response(url, timeout):
                stream = io.BytesIO(archives[url.rsplit('/', 1)[1]])
                stream.headers = {'Content-Length': str(len(stream.getvalue()))}
                return stream
            with patch.dict(DATASETS, {'mnist': definition}), patch('dataset.urlopen', side_effect=response) as request:
                data = download_dataset('mnist', folder / 'cache')
                self.assertEqual(data.input_dim, 784)
                self.assertEqual(request.call_count, 4)
                download_dataset('mnist', folder / 'cache')
                self.assertEqual(request.call_count, 4)
                cached = folder / 'cache' / 'mnist' / IDX_FILES[0]
                cached.write_bytes(b'corrupt')
                download_dataset('mnist', folder / 'cache')
                self.assertEqual(request.call_count, 5)
                self.assertEqual(cached.read_bytes(), archives[IDX_FILES[0]])
                event = Event()
                event.set()
                with self.assertRaises(InterruptedError):
                    download_dataset('mnist', folder / 'cancelled', cancel=event)
                self.assertEqual(request.call_count, 5)
            bad_definition = {**definition, 'md5': ('0' * 32, *definition['md5'][1:])}
            with patch.dict(DATASETS, {'mnist': bad_definition}), patch('dataset.urlopen', side_effect=response):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    download_dataset('mnist', folder / 'bad-cache')
                self.assertFalse((folder / 'bad-cache' / 'mnist' / IDX_FILES[0]).exists())
                self.assertFalse(list((folder / 'bad-cache').rglob('*.part')))

    def test_auto_architecture_budget_and_dataset_model_compatibility(self) -> None:
        config = NetworkConfig.create([64, 512, 512, 10]).for_dataset(4096, 3)
        self.assertEqual(config.architecture[0], 4096)
        self.assertEqual(config.architecture[-1], 3)
        self.assertLessEqual(config.parameter_count, 2000000)
        self.assertEqual(len(config.architecture), 4)
        with tempfile.TemporaryDirectory() as root:
            lab = Laboratory(NeuralNetwork([64, 16, 10], seed=42), DigitsDataset(), root)
            old = lab.models_dir / lab.save_model()
            data = ImageDataset(np.zeros((12, 28, 28), dtype=np.uint8), np.repeat([0, 1], 6), 'Test', ['A', 'B'])
            lab.use_dataset(data)
            self.assertEqual(lab.network.architecture, [784, 16, 2])
            self.assertEqual(lab.network.training_metadata['epochs'], 0)
            sample = lab.probe_image(np.zeros((28, 28)))
            self.assertIsNone(sample['label'])
            self.assertEqual(len(sample['output']), 2)
            with self.assertRaises(ValueError):
                lab.load_model(old)
            self.assertEqual(lab.network.architecture, [784, 16, 2])
            new = lab.models_dir / lab.save_model()
            self.assertEqual(lab.model_info(new)['dataset']['class_names'], ['A', 'B'])
            lab.load_model(new)
            self.assertEqual(lab.network.dataset_metadata['image_shape'], [28, 28])
            incompatible = ImageDataset(np.zeros((12, 28, 28), dtype=np.uint8), np.repeat([0, 1], 6), 'Other', ['X', 'Y'])
            lab.use_dataset(incompatible)
            with self.assertRaises(ValueError):
                lab.load_model(new)
            self.assertEqual(lab.network.dataset_metadata['class_names'], ['X', 'Y'])

class DrawingChecks(unittest.TestCase):

    def test_strokes_erase_undo_center_and_bounds(self) -> None:
        canvas = DrawingCanvas((28, 28))
        canvas.begin_stroke(2, 2)
        canvas.stroke_to(10, 10)
        canvas.end_stroke()
        self.assertTrue(all((canvas.pixels[i, i] == 1 for i in range(2, 11))))
        original = canvas.pixels.copy()
        canvas.begin_stroke(5, 5, erase=True)
        canvas.end_stroke()
        self.assertEqual(canvas.pixels[5, 5], 0)
        canvas.undo()
        np.testing.assert_array_equal(canvas.pixels, original)
        canvas.center()
        self.assertGreater(canvas.pixels.sum(), 0)
        canvas.clear()
        self.assertEqual(canvas.pixels.sum(), 0)
        canvas.undo()
        self.assertGreater(canvas.pixels.sum(), 0)
        canvas.dab(-10, 99)
        self.assertEqual(canvas.cursor, (0, 27))
        with self.assertRaises(ValueError):
            canvas.set_image(np.zeros((8, 8)))

class DatasetInterfaceChecks(unittest.IsolatedAsyncioTestCase):

    def make_ui(self, root, inp, dataset, output=None):
        return DianeTUI(NeuralNetwork([dataset.input_dim, 16, len(dataset.class_names)], 0.01, 42), dataset, root, input=inp, output=output or SizedOutput())

    def test_mouse_live_inference_and_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            data = ImageDataset(np.zeros((12, 28, 28), dtype=np.uint8), np.repeat([0, 1], 6), 'Test', ['A', 'B'])
            ui = self.make_ui(root, inp, data)
            ui.open_page('Drawing')
            ui.build_page()
            down = MouseEvent(Point(0, 0), MouseEventType.MOUSE_DOWN, MouseButton.LEFT, frozenset())
            move = MouseEvent(Point(0, 0), MouseEventType.MOUSE_MOVE, MouseButton.LEFT, frozenset())
            up = MouseEvent(Point(0, 0), MouseEventType.MOUSE_UP, MouseButton.LEFT, frozenset())
            ui.drawing_mouse(2, 2)(down)
            ui.drawing_mouse(12, 12)(move)
            ui.drawing_mouse(12, 12)(up)
            self.assertGreater(ui.canvas.pixels.sum(), 10)
            np.testing.assert_array_equal(ui.drawing_probe['output'], ui.network.compute_output(ui.canvas.pixels.ravel()))
            ui.inspect_drawing()
            self.assertEqual(ui.page, 'Network')
            self.assertIsNone(ui.sample['label'])
            self.assertEqual(ui.sample['image'].shape, (28, 28))
            ui.build_page()
            self.assertLessEqual(len(ui.main_rows), 18)

    def test_drawing_prediction_refreshes_when_weights_change(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp, DigitsDataset())
            ui.open_page('Drawing')
            ui.paint_cursor()
            self.assertIsNotNone(ui.drawing_probe)
            ui.settings.update(epochs=1, autosave=False)
            ui.start_training()
            ui.worker.join(5)
            self.assertIsNone(ui.drawing_probe)
            ui.page_drawing()
            np.testing.assert_array_equal(ui.drawing_probe['output'], ui.network.compute_output(ui.canvas.pixels.ravel()))
            ui.reset_model()
            ui.reset_model()
            self.assertIsNone(ui.drawing_probe)
            ui.page_drawing()
            ui.apply_architecture()
            ui.apply_architecture()
            self.assertIsNone(ui.drawing_probe)

    def test_browser_filters_and_atomic_async_import(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            folder = Path(root) / 'images'
            make_custom_folder(folder)
            ui = self.make_ui(root, inp, DigitsDataset())
            ui.page = 'Datasets'
            ui.dataset_choice = 'custom'
            ui.dataset_folder = str(folder)
            ui.custom_height, ui.custom_width = (12, 20)
            ui.start_dataset_load()
            ui.dataset_worker.join(5)
            ui.finish_dataset_load()
            self.assertEqual(ui.network.architecture, [240, 16, 2])
            self.assertEqual(ui.canvas.pixels.shape, (12, 20))
            ui.cycle_browse_class()
            self.assertEqual(ui.sample['label'], 0)
            ui.cycle_split()
            self.assertEqual(ui.sample['label'], 0)
            ui.browse_sample()
            self.assertEqual(ui.sample['label'], 0)
            old_dataset = ui.dataset
            old_weights = ui.network.snapshot()
            ui.dataset_folder = str(folder / 'missing')
            ui.start_dataset_load()
            ui.dataset_worker.join(5)
            ui.finish_dataset_load()
            self.assertIs(ui.dataset, old_dataset)
            np.testing.assert_array_equal(ui.network.weights[0], old_weights[0][0])
            self.assertFalse(ui.dataset_loading)

    def test_generic_layouts_all_layers_and_custom_classes(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            output = SizedOutput()
            for shape, classes in (((28, 28), 10), ((12, 20), 3), ((64, 64), 16)):
                dataset = ImageDataset(np.zeros((classes * 3, *shape), dtype=np.uint8), np.repeat(np.arange(classes), 3), 'Custom', [f'Class {i}' for i in range(classes)])
                ui = self.make_ui(root, inp, dataset, output)
                ui.laboratory.configure(NetworkConfig.create([dataset.input_dim] + [4] * 8 + [classes]))
                ui.inspect_sample()
                ui.sync_draft()
                for width, height in ((80, 24), (120, 30), (160, 40)):
                    output.width, output.height = (width, height)
                    for page in ui.PAGES[:-1]:
                        ui.page = page
                        ui.build_page()
                        with self.subTest(shape=shape, classes=classes, page=page, width=width):
                            self.assertLessEqual(len(ui.main_rows), height - 6)
                            self.assertTrue(all((sum((get_cwidth(f[1].rstrip('\n')) for f in row)) <= width - 20 for row in ui.main_rows)))
                            if page == 'Network':
                                flat = ''.join((f[1] for row in ui.main_rows for f in row))
                                for layer in range(1, 9):
                                    self.assertIn(f'H{layer}', flat)
                                self.assertIn('IMAGE', flat)
                ui.page = 'Datasets'
                ui.dataset_choice = 'custom'
                output.width, output.height = (80, 24)
                ui.build_page()
                self.assertLessEqual(len(ui.main_rows), 18)
                ui.evaluate('test')
                ui.page = 'Evaluation'
                ui.build_page()
                self.assertLessEqual(len(ui.main_rows), 18)

    async def test_keyboard_drawing_and_image_import(self) -> None:
        with tempfile.TemporaryDirectory() as root, create_pipe_input() as inp:
            ui = self.make_ui(root, inp, DigitsDataset())
            task = asyncio.create_task(ui.app.run_async())
            try:
                await asyncio.sleep(0.1)
                ui.open_page('Drawing')
                inp.send_text('\x1b[C ')
                await asyncio.sleep(0.1)
                self.assertGreater(ui.canvas.pixels.sum(), 0)
                inp.send_text('d\x1b[B')
                await asyncio.sleep(0.1)
                self.assertTrue(ui.canvas.draw_on_move)
                self.assertGreater(ui.canvas.pixels.sum(), 1)
                inp.send_text('c')
                await asyncio.sleep(0.1)
                self.assertEqual(ui.canvas.pixels.sum(), 0)
                path = Path(root) / 'my image.png'
                image = np.full((24, 20), 255, dtype=np.uint8)
                image[5:20, 6:13] = 0
                Image.fromarray(image).save(path)
                ui.start_edit('image_path')
                inp.send_text('\x01' + str(path) + '\r')
                await asyncio.sleep(0.1)
                self.assertIsNone(ui.editing)
                self.assertGreater(ui.canvas.pixels.sum(), 0)
                self.assertIsNotNone(ui.drawing_probe)
            finally:
                ui.app.exit()
                await task
if __name__ == '__main__':
    unittest.main(verbosity=2)
