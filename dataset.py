import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


class DigitsDataset:
    def __init__(self, test_size=0.2, validation_size=0.15, seed=42):
        if not 0 < test_size < 1 or not 0 < validation_size < 1 - test_size:
            raise ValueError('Invalid dataset split proportions.')
        digits = load_digits()
        self.images = digits.images.astype(np.float64) / 16.0
        self.inputs = digits.data.astype(np.float64) / 16.0
        self.labels = digits.target.astype(int)
        self.targets = np.eye(10)[self.labels]
        remaining, self.test_indices = train_test_split(
            np.arange(len(self.inputs)),
            test_size=test_size,
            random_state=seed,
            stratify=self.labels,
        )
        self.train_indices, self.validation_indices = train_test_split(
            remaining,
            test_size=validation_size / (1 - test_size),
            random_state=seed,
            stratify=self.labels[remaining],
        )
        self.training = list(zip(self.inputs[self.train_indices], self.targets[self.train_indices]))
        self.validation = list(zip(self.inputs[self.validation_indices], self.targets[self.validation_indices]))
        self.testing = list(zip(self.inputs[self.test_indices], self.targets[self.test_indices]))
        self.splits = {
            'train': self.train_indices,
            'training': self.train_indices,
            'validation': self.validation_indices,
            'val': self.validation_indices,
            'test': self.test_indices,
            'testing': self.test_indices,
        }

    def get_split(self, name):
        key = name.lower()
        if key not in self.splits:
            raise ValueError('Unknown dataset split.')
        indices = self.splits[key]
        return list(zip(self.inputs[indices], self.targets[indices]))

    def sample(self, split='test', index=None, random_state=None):
        indices = self.splits[split.lower()]
        if index is None:
            rng = np.random.default_rng(random_state)
            local_index = int(rng.integers(0, len(indices)))
        else:
            local_index = int(index)
            if local_index < 0 or local_index >= len(indices):
                raise IndexError('Sample index out of range.')
        global_index = int(indices[local_index])
        return {
            'split': split.lower(),
            'local_index': local_index,
            'global_index': global_index,
            'input': self.inputs[global_index].copy(),
            'target': self.targets[global_index].copy(),
            'label': int(self.labels[global_index]),
            'image': self.images[global_index].copy(),
        }

    def summary(self):
        return {
            'total': len(self.inputs),
            'train': len(self.train_indices),
            'validation': len(self.validation_indices),
            'test': len(self.test_indices),
        }
