"""NumPy 2 RNG arrays survive reading in the Isaac NumPy 1 environment."""

import base64
import io

import numpy as np

from holomotion.src.utils.numpy_pickle import Unpickler


def test_read_numpy2_uint32_rng_state_without_import_aliases():
    # NumPy 2.5.4, protocol 4; includes the uint32 upper bound.
    payload = base64.b64decode(
        "gASVlQAAAAAAAACMFm51bXB5Ll9jb3JlLm11bHRpYXJyYXmUjAxfcmVjb25zdHJ1"
        "Y3SUk5SMBW51bXB5lIwHbmRhcnJheZSTlEsAhZRDAWKUh5RSlChLAUsDhZRoA4wF"
        "ZHR5cGWUk5SMAnU0lImIh5RSlChLA4wBPJROTk5K/////0r/////SwB0lGKJQwwA"
        "AAAAAQAAAP////+UdJRiLg=="
    )
    actual = Unpickler(io.BytesIO(payload)).load()
    np.testing.assert_array_equal(
        actual, np.array([0, 1, 2**32 - 1], np.uint32)
    )
    assert actual.dtype == np.dtype("uint32")
