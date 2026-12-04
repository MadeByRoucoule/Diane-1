import unittest

import numpy as np

from dataset import DigitsDataset


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = DigitsDataset()

    def test_split_sizes(self):
        self.assertEqual(len(self.dataset.training), 1167)
        self.assertEqual(len(self.dataset.testing), 360)
        self.assertEqual(len(self.dataset.validation), 270)

    def test_disjoint_indices(self):
        train = set(self.dataset.train_indices)
        test = set(self.dataset.test_indices)
        validation = set(self.dataset.validation_indices)
        self.assertFalse(train & test or train & validation or test & validation)
        self.assertEqual(train | test | validation, set(range(1797)))

    def test_normalization_and_labels(self):
        for samples in (self.dataset.training, self.dataset.validation, self.dataset.testing):
            inputs, targets = map(np.asarray, zip(*samples))
            self.assertEqual(inputs.shape, (len(samples), 64))
            self.assertEqual(targets.shape, (len(samples), 10))
            self.assertTrue(np.all((inputs >= 0) & (inputs <= 1)))
            self.assertTrue(np.all((targets == 0) | (targets == 1)))
            np.testing.assert_array_equal(targets.sum(axis=1), np.ones(len(samples)))
            self.assertEqual(set(targets.argmax(axis=1)), set(range(10)))

    def test_reproducibility(self):
        repeated = DigitsDataset()
        np.testing.assert_array_equal(self.dataset.train_indices, repeated.train_indices)
        np.testing.assert_array_equal(self.dataset.test_indices, repeated.test_indices)
        np.testing.assert_array_equal(self.dataset.validation_indices, repeated.validation_indices)

    def test_sample(self):
        item = self.dataset.sample('test', 0)
        self.assertEqual(item['input'].shape, (64,))
        self.assertEqual(item['target'].shape, (10,))
        self.assertEqual(item['image'].shape, (8, 8))
        self.assertIn(item['label'], range(10))


if __name__ == '__main__':
    unittest.main()
