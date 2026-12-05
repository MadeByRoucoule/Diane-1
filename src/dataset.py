from __future__ import annotations

from collections.abc import Callable, Sequence
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from threading import Event
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from definitions import Array, DigitSample, PathInput

FASHION_CLASSES = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot')
IDX_FILES = ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
             't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz')
DATASETS = {
    'mnist': {
        'name': 'MNIST', 'url': 'https://ossci-datasets.s3.amazonaws.com/mnist/',
        'md5': ('f68b3c2dcbeaaa9fbdd348bbdeb94873', 'd53e105ee54ea40749a09fcbcd1e9432',
                '9fb629c4189551a2d022fa330f9573f3', 'ec29112dd5afa0611ce80d1b7f02629c'),
    },
    'fashion-mnist': {
        'name': 'Fashion-MNIST',
        'url': 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/',
        'md5': ('8d4fb7e6c68d591d4c3dfef9ec88bf0d', '25c81989df183df01b3e8a0aad5dffbe',
                'bef4ecab320f06d8554ea6380940ec79', 'bb300cfdad3c16e7a12a480ee83cd310'),
    },
}
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}


class SampleView(Sequence):
    """Index-backed dataset split; pixel matrices are not duplicated by the UI."""
    def __init__(self, dataset: ImageDataset, indices: np.ndarray) -> None:
        self.dataset, self.indices = dataset, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return SampleView(self.dataset, self.indices[index])
        global_index = self.indices[index]
        return self.dataset.inputs[global_index], self.dataset.targets[global_index]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return self.dataset.inputs[self.indices], self.dataset.targets[self.indices]


class ImageDataset:
    def __init__(self, images: np.ndarray, labels: np.ndarray, name: str,
                 class_names: Sequence[str], *, key: str = 'custom', seed: int = 42,
                 official_train_count: int | None = None, test_size: float = .2,
                 validation_size: float = .15, preprocessing: str = 'auto') -> None:
        images = np.asarray(images)
        labels = np.asarray(labels)
        if images.ndim != 3 or not 1 <= images.shape[1] <= 64 or not 1 <= images.shape[2] <= 64:
            raise ValueError('Images must have shape (samples, height, width), up to 64 x 64.')
        if labels.shape != (len(images),) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('Provide one integer label per image.')
        if not 2 <= len(class_names) <= 100 or any(not isinstance(n, str) or not n for n in class_names):
            raise ValueError('Use 2 to 100 named classes.')
        if len(set(class_names)) != len(class_names) or np.any((labels < 0) | (labels >= len(class_names))):
            raise ValueError('Invalid or duplicate classes.')
        normalized = images.astype(np.float32)
        if images.dtype == np.uint8:
            normalized /= 255.
        if not np.isfinite(normalized).all() or np.any((normalized < 0) | (normalized > 1)):
            raise ValueError('Pixels must be finite and normalized to [0, 1].')
        self.images = normalized
        self.image_shape = tuple(map(int, images.shape[1:]))
        self.input_dim = int(np.prod(self.image_shape))
        self.inputs = self.images.reshape(len(images), -1)
        self.labels = labels.astype(np.int64)
        self.class_names = tuple(class_names)
        self.name, self.key, self.preprocessing = name, key, preprocessing
        self.targets = np.eye(len(class_names), dtype=np.float32)[self.labels]
        indices = np.arange(len(images))
        if official_train_count is not None:
            if not 0 < official_train_count < len(images):
                raise ValueError('Invalid official train/test boundary.')
            pool = indices[:official_train_count]
            self.test_indices = indices[official_train_count:]
            self.train_indices, self.validation_indices = train_test_split(
                pool, test_size=.1, random_state=seed, stratify=self.labels[pool])
        elif key == 'digits':
            if not 0 < test_size < 1 or not 0 < validation_size < 1 - test_size:
                raise ValueError('Invalid dataset split proportions.')
            remaining, self.test_indices = train_test_split(indices, test_size=test_size,
                random_state=seed, stratify=self.labels)
            self.train_indices, self.validation_indices = train_test_split(remaining,
                test_size=validation_size/(1-test_size), random_state=seed, stratify=self.labels[remaining])
        else:
            # Keep each class in every split, even in small user datasets.
            rng = np.random.default_rng(seed)
            train, validation, test = [], [], []
            for label in range(len(class_names)):
                group = rng.permutation(indices[self.labels == label])
                if len(group) < 3:
                    raise ValueError(f'Class {class_names[label]} needs at least 3 images (train/validation/test).')
                n_test, n_val = max(1, round(len(group)*.2)), max(1, round(len(group)*.15))
                test.extend(group[:n_test])
                validation.extend(group[n_test:n_test+n_val])
                train.extend(group[n_test+n_val:])
            self.train_indices = rng.permutation(np.array(train, dtype=int))
            self.validation_indices = np.array(validation, dtype=int)
            self.test_indices = np.array(test, dtype=int)
        if any(len(part) == 0 for part in (self.train_indices, self.validation_indices, self.test_indices)):
            raise ValueError('Each dataset split must contain samples.')
        self.splits = {'train': self.train_indices, 'training': self.train_indices,
                       'validation': self.validation_indices, 'val': self.validation_indices,
                       'test': self.test_indices, 'testing': self.test_indices}
        self.training, self.validation, self.testing = (self.get_split(key) for key in ('train', 'validation', 'test'))

    @property
    def spec(self) -> dict:
        return {'key': self.key, 'name': self.name, 'image_shape': list(self.image_shape),
                'class_names': list(self.class_names), 'preprocessing': self.preprocessing}

    def get_split(self, name: str) -> SampleView:
        if name.lower() not in self.splits:
            raise ValueError('Unknown dataset split.')
        return SampleView(self, self.splits[name.lower()])

    def sample(self, split: str = 'test', index: int | None = None,
               random_state: int | None = None) -> DigitSample:
        indices = self.splits[split.lower()]
        local_index = int(np.random.default_rng(random_state).integers(len(indices))) if index is None else int(index)
        if not 0 <= local_index < len(indices):
            raise IndexError('Sample index out of range.')
        global_index = int(indices[local_index])
        return {'split': split.lower(), 'local_index': local_index, 'global_index': global_index,
                'input': self.inputs[global_index].copy(), 'target': self.targets[global_index].copy(),
                'label': int(self.labels[global_index]), 'image': self.images[global_index].copy()}

    def summary(self) -> dict[str, int]:
        return {'total': len(self.inputs), 'train': len(self.train_indices),
                'validation': len(self.validation_indices), 'test': len(self.test_indices)}


class DigitsDataset(ImageDataset):
    def __init__(self, test_size: float = .2, validation_size: float = .15, seed: int = 42) -> None:
        digits = load_digits()
        super().__init__(digits.images / 16., digits.target, 'Digits', tuple(map(str, range(10))),
                         key='digits', seed=seed, test_size=test_size, validation_size=validation_size,
                         preprocessing='auto')


def read_idx(path: PathInput) -> np.ndarray:
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as file:
        header = file.read(4)
        if len(header) != 4 or header[:3] != b'\x00\x00\x08' or header[3] not in (1, 3):
            raise ValueError('Invalid IDX header; expected uint8 images or labels.')
        dimensions = header[3]
        raw_shape = file.read(4 * dimensions)
        if len(raw_shape) != 4 * dimensions:
            raise ValueError('Truncated IDX dimensions.')
        shape = struct.unpack('>' + 'I' * dimensions, raw_shape)
        if not 1 <= shape[0] <= 100_000 or (dimensions == 3 and not all(1 <= n <= 64 for n in shape[1:])):
            raise ValueError('Invalid IDX image count or dimensions.')
        count = int(np.prod(shape))
        payload = file.read(count + 1)
        if len(payload) != count:
            raise ValueError('IDX payload length does not match its header.')
    return np.frombuffer(payload, dtype=np.uint8).reshape(shape)


def load_idx_dataset(folder: PathInput, kind: str = 'mnist', *, verify: bool = False) -> ImageDataset:
    if kind not in DATASETS:
        raise ValueError('Select MNIST or Fashion-MNIST.')
    folder = Path(folder)
    arrays = []
    for i, filename in enumerate(IDX_FILES):
        path = folder / filename
        if not path.exists():
            path = folder / filename.removesuffix('.gz')
        if verify and path.suffix == '.gz' and hashlib.md5(path.read_bytes()).hexdigest() != DATASETS[kind]['md5'][i]:
            raise ValueError(f'Checksum mismatch for {filename}.')
        arrays.append(read_idx(path))
    train, labels, test, test_labels = arrays
    if train.ndim != 3 or test.ndim != 3 or train.shape[1:] != (28, 28) or test.shape[1:] != (28, 28):
        raise ValueError('MNIST and Fashion-MNIST images must be 28 x 28.')
    if labels.ndim != 1 or test_labels.ndim != 1 or len(train) != len(labels) or len(test) != len(test_labels):
        raise ValueError('IDX image and label counts do not match.')
    classes = FASHION_CLASSES if kind == 'fashion-mnist' else tuple(map(str, range(10)))
    return ImageDataset(np.concatenate([train, test]), np.concatenate([labels, test_labels]),
                        DATASETS[kind]['name'], classes, key=kind, official_train_count=len(train))


def download_dataset(kind: str, cache: PathInput, progress: Callable[[str], None] = lambda _: None,
                     cancel: Event | None = None) -> ImageDataset:
    if kind not in DATASETS:
        raise ValueError('Unknown dataset.')
    definition = DATASETS[kind]
    folder = Path(cache) / kind
    folder.mkdir(parents=True, exist_ok=True)
    for filename, checksum in zip(IDX_FILES, definition['md5']):
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Dataset loading cancelled.')
        destination = folder / filename
        if destination.exists() and hashlib.md5(destination.read_bytes()).hexdigest() == checksum:
            progress('Cached: ' + filename)
            continue
        temporary = None
        try:
            progress('Downloading: ' + filename)
            with urlopen(definition['url'] + filename, timeout=30) as response:
                total = int(response.headers.get('Content-Length', 0))
                received, digest = 0, hashlib.md5()
                with tempfile.NamedTemporaryFile('wb', dir=folder, suffix='.part', delete=False) as file:
                    temporary = Path(file.name)
                    while chunk := response.read(256 * 1024):
                        if cancel is not None and cancel.is_set():
                            raise InterruptedError('Dataset loading cancelled.')
                        received += len(chunk)
                        if received > 64 * 1024 * 1024:
                            raise ValueError('Dataset archive is larger than expected.')
                        file.write(chunk)
                        digest.update(chunk)
                        progress(f'{filename}: {received / max(total, received):.0%}')
                if digest.hexdigest() != checksum:
                    raise ValueError('Downloaded checksum mismatch: ' + filename)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Dataset loading cancelled.')
    progress('Reading and splitting images...')
    return load_idx_dataset(folder, kind)


def preprocess_image(path: PathInput, shape: tuple[int, int], invert: str = 'auto') -> np.ndarray:
    height, width = shape
    if not 1 <= height <= 64 or not 1 <= width <= 64 or invert not in ('auto', 'on', 'off'):
        raise ValueError('Use image dimensions 1-64 and inversion auto/on/off.')
    with Image.open(Path(path).expanduser()) as source:
        source = ImageOps.exif_transpose(source)
        rgba = source.convert('RGBA')
        background = Image.new('RGBA', rgba.size, 'white')
        background.alpha_composite(rgba)
        gray = np.asarray(background.convert('L'), dtype=np.float32) / 255.
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if invert == 'on' or (invert == 'auto' and float(np.median(border)) > .5):
        gray = 1 - gray
    image = Image.fromarray(np.uint8(np.clip(gray * 255, 0, 255)))
    image = ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)
    canvas = Image.new('L', (width, height), 0)
    canvas.paste(image, ((width-image.width)//2, (height-image.height)//2))
    return np.asarray(canvas, dtype=np.float32) / 255.


def load_image_folder(folder: PathInput, shape: tuple[int, int] = (28, 28), invert: str = 'auto',
                      progress: Callable[[str], None] = lambda _: None, cancel: Event | None = None) -> ImageDataset:
    folder = Path(folder).expanduser().resolve()
    classes = sorted((path for path in folder.iterdir() if path.is_dir() and not path.name.startswith('.')), key=lambda p: p.name.casefold())
    if not 2 <= len(classes) <= 100:
        raise ValueError('Choose a folder containing 2-100 class subfolders, with at least 3 images per class.')
    images, labels = [], []
    for label, directory in enumerate(classes):
        files = sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file())
        if len(files) < 3:
            raise ValueError(f'Class {directory.name} needs at least 3 images.')
        for path in files:
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Dataset loading cancelled.')
            if len(images) >= 70_000:
                raise ValueError('Custom datasets support at most 70,000 images.')
            try:
                images.append(preprocess_image(path, shape, invert))
            except (OSError, ValueError) as error:
                raise ValueError(f'Cannot decode {path.name}: {error}') from error
            labels.append(label)
            if len(images) % 25 == 0:
                progress(f'Imported {len(images)} images...')
    return ImageDataset(np.stack(images), np.array(labels), folder.name, [path.name for path in classes],
                        key='custom', preprocessing=invert)


def load_json_dataset(
    filename: PathInput, input_dim: int, num_classes: int
) -> tuple[list[tuple[Array, Array]], int, int]:
    with Path(filename).open(encoding='utf-8') as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError('Dataset must be a mapping of class labels to examples.')

    samples = []

    for label, examples in sorted(data.items(), key=lambda item: int(item[0])):
        digit = int(label)
        if not 0 <= digit < num_classes or not isinstance(examples, list):
            raise ValueError(f'Invalid class: {label}')

        for example in examples:
            sample = np.asarray(example, dtype=np.float64).reshape(-1)
            if sample.shape != (input_dim,) or not np.isfinite(sample).all():
                raise ValueError('Invalid input dimensions or values.')
            if np.any((sample < 0) | (sample > 1)):
                raise ValueError('Dataset pixels must be between 0 and 1.')
            expected = np.zeros(num_classes)
            expected[digit] = 1.0
            samples.append((sample, expected))

    if not samples:
        raise ValueError('Dataset is empty.')

    return samples, input_dim, num_classes
