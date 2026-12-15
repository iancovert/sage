import unittest

import numpy as np

import sage


class TestMarginalImputers(unittest.TestCase):
    def test_float32_class_probabilities(self):
        probabilities = np.array([0.05, 0.4, 0.55], dtype=np.float32)

        def model(x):
            return np.tile(probabilities, (len(x), 1))

        data = np.zeros((1024, 2), dtype=np.float32)
        x = np.ones((2, 2), dtype=np.float32)
        for imputer in (
            sage.MarginalImputer(model, data),
            sage.GroupedMarginalImputer(model, data, [[0, 1]]),
        ):
            with self.subTest(imputer=type(imputer).__name__):
                mask = np.zeros((len(x), imputer.num_groups), dtype=bool)
                actual = imputer(x, mask)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, model(x))

    def test_float32_regression_cancellation(self):
        def model(x):
            return x[:, 0]

        data = np.array([[1e8], [1], [-1e8]], dtype=np.float32)
        x = np.zeros((2, 1), dtype=np.float32)
        mask = np.zeros_like(x, dtype=bool)
        for imputer in (
            sage.MarginalImputer(model, data),
            sage.GroupedMarginalImputer(model, data, [[0]]),
        ):
            with self.subTest(imputer=type(imputer).__name__):
                actual = imputer(x, mask)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, np.full(2, np.float32(1 / 3)))
