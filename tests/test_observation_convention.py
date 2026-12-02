"""Protect the stored CMB correction and the associated likelihood checks."""

import hashlib
import json
import unittest

import jax
import numpy as np

from global21cm_benchmark import Dataset, Likelihood, forward_model
from global21cm_benchmark.forward_model import DATA_DIR, TENSOR_DIR


class ObservationConventionTests(unittest.TestCase):
    def test_all_observations_are_corrected_and_loaded_without_another_shift(self):
        manifest = json.loads((DATA_DIR / "observation_convention.json").read_text())
        self.assertEqual(manifest["subtracted_temperature_K"], 2.725)
        expected = {f"dataset_{i:02d}/observation_{i:02d}.npy" for i in range(100)}
        self.assertEqual(set(manifest["files"]), expected)
        for index in range(100):
            name = f"dataset_{index:02d}/observation_{index:02d}.npy"
            path = DATA_DIR / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             manifest["files"][name]["corrected_sha256"], name)
            stored = np.load(path, allow_pickle=False)
            self.assertEqual(stored.shape, (86, 37))
            self.assertEqual(stored.dtype, np.dtype("float64"))
            np.testing.assert_array_equal(Dataset(index).observation, stored)

    def test_pointwise_reference_uses_the_corrected_observation(self):
        likelihood = Likelihood(Dataset(0))
        with np.load(TENSOR_DIR / "reference_evaluation.npz", allow_pickle=False) as reference:
            for method, parameters, scalar in (
                (likelihood.evaluate_collapsed, "direct_parameters", "marginalised_log_likelihood"),
                (likelihood.evaluate_full, "full_parameters", "full_log_likelihood"),
            ):
                actual = float(jax.jit(method)(reference[parameters]))
                # Independent SVD/NumPy values differ by about 0.05 from the
                # original JAX calculation at this low-likelihood prior point.
                np.testing.assert_allclose(actual, reference[scalar], rtol=0, atol=0.1)
            p = reference["full_parameters"]
            prediction = jax.jit(forward_model)(p[:30], p[30:130], p[130:136])
            np.testing.assert_allclose(prediction, reference["forward_model"], rtol=0, atol=5e-7)


if __name__ == "__main__":
    unittest.main()
