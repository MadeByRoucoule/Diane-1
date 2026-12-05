from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from architecture import NetworkConfig
from dataset import ImageDataset
from network import NeuralNetwork, ModelStore, evaluate
from training import Trainer
from definitions import Evaluation, PathInput, Probe


class Laboratory:
    def __init__(self, network: NeuralNetwork, dataset: ImageDataset, root: PathInput) -> None:
        self.network = network
        self.dataset = dataset
        self.network.dataset_metadata = dataset.spec
        self.trainer = Trainer(network)
        self.models_dir = Path(root).resolve() / 'models'
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._model_info_cache: dict[Path, tuple[tuple[int, int], dict]] = {}
    def probe(self, split: str, index: int) -> Probe:
        sample = self.dataset.sample(split, index)
        return self.inspect(sample)

    def probe_image(self, image: np.ndarray) -> Probe:
        image = np.asarray(image, dtype=np.float64)
        if image.shape != self.dataset.image_shape:
            raise ValueError('Image shape does not match the active dataset.')
        if not np.isfinite(image).all() or np.any((image < 0) | (image > 1)):
            raise ValueError('Image pixels must be normalized to [0, 1].')
        return self.inspect({'split': 'drawing', 'local_index': 0, 'global_index': -1,
                             'input': image.ravel(), 'image': image.copy(), 'label': None,
                             'target': np.zeros(len(self.dataset.class_names))})

    def inspect(self, sample: dict) -> Probe:
        with self.network.locked():
            details = self.network.forward_details(sample['input'])
            predicted = details['prediction']
            layers = [details['input'], *details['hidden_activations'], details['output']]
            # Select neurons by actual activation * outgoing weight, working backwards.
            indices = [list(range(len(layer))) for layer in layers]
            indices[-1] = [predicted] + [i for i in range(len(layers[-1])) if i != predicted]
            targets = [predicted]
            for i in range(len(layers) - 2, -1, -1):
                signals = layers[i][:, None] * self.network.weights[i][:, targets]
                scores = np.max(np.abs(signals), axis=1)
                indices[i] = [int(value) for value in np.argsort(scores)[::-1][:6]]
                targets = indices[i]
            connections = []
            for i, weight in enumerate(self.network.weights):
                connections.append([
                    (source, target, float(layers[i][source] * weight[source, target]))
                    for source in indices[i] for target in indices[i + 1]
                ])
            values = layers[-2] * self.network.weights[-1][:, predicted]
            order = np.argsort(np.abs(values))[::-1][:5]
            contributions = [(int(neuron), float(values[neuron])) for neuron in order]
            return {
                **sample, **details, 'contributions': contributions,
                'layer_values': layers, 'node_indices': indices, 'connections': connections,
                'output_bias': float(self.network.biases[-1][predicted]),
            }

    def configure(self, config: NetworkConfig) -> None:
        candidate = NeuralNetwork.from_config(config)
        self._use_candidate(candidate)

    def _use_candidate(self, candidate: NeuralNetwork) -> None:
        if candidate.architecture[0] != self.dataset.input_dim or candidate.architecture[-1] != len(self.dataset.class_names):
            raise ValueError(f'Activate the matching dataset first: model uses {candidate.architecture[0]} inputs and {candidate.architecture[-1]} classes.')
        spec = candidate.dataset_metadata
        if spec is not None and (spec['image_shape'] != list(self.dataset.image_shape) or spec['class_names'] != list(self.dataset.class_names)):
            raise ValueError('Model classes or image shape differ. Activate its dataset first.')
        candidate.dataset_metadata = self.dataset.spec
        self.network.adopt(candidate)
        self.trainer.clear_history()

    def use_dataset(self, dataset: ImageDataset) -> None:
        config = self.network.config.for_dataset(dataset.input_dim, len(dataset.class_names))
        candidate = NeuralNetwork.from_config(config)
        candidate.dataset_metadata = dataset.spec
        self.network.adopt(candidate)
        self.dataset = dataset
        self.trainer.clear_history()

    def evaluate(self, split: str) -> Evaluation:
        return {'split': split, **evaluate(self.network, self.dataset.get_split(split), True)}
    def model_files(self) -> list[Path]:
        return sorted(self.models_dir.glob('*.json'), reverse=True)
    def _model_path(self, path: PathInput) -> Path:
        resolved = Path(path).resolve()
        if resolved.parent != self.models_dir.resolve() or resolved.suffix.lower() != '.json':
            raise ValueError('Select a JSON file in the models folder.')
        return resolved

    def model_info(self, path: PathInput) -> dict:
        path = self._model_path(path)
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = self._model_info_cache.get(path)
        if cached is None or cached[0] != signature:
            info = ModelStore.describe(path)
            self._model_info_cache[path] = (signature, info)
        return self._model_info_cache[path][1]

    def rename_model(self, path: PathInput, name: str) -> Path:
        source = self._model_path(path)
        name = name.strip()
        if name.lower().endswith('.json'):
            name = name[:-5]
        if (not name or len(name) > 100 or name.startswith('.') or name.endswith(('.', ' '))
                or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in name)):
            raise ValueError('Use 1-100 characters without path separators or special filename characters.')
        reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
        if name.split('.')[0].upper() in reserved:
            raise ValueError('This filename is reserved by Windows.')
        destination = source.with_name(name + '.json')
        if destination.name == source.name:
            return source
        if any(other.name.casefold() == destination.name.casefold() and other.name != source.name
               for other in source.parent.iterdir()):
            raise ValueError('A model with that name already exists.')
        source.rename(destination)
        self._model_info_cache.pop(source, None)
        self._model_info_cache.pop(destination, None)
        return destination

    def save_model(self) -> str:
        name = datetime.now().strftime('diane_%Y%m%d_%H%M%S_%f.json')
        ModelStore.save(self.network, self.models_dir / name)
        return name
    def load_model(self, path: PathInput) -> None:
        self._use_candidate(ModelStore.read(path))
    def reset(self) -> None:
        self.network.setup_network()
        self.trainer.clear_history()
