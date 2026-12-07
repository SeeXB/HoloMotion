"""Read trusted NumPy 2 checkpoint state in the pinned NumPy 1 runtime."""

import pickle

import numpy as np


class Unpickler(pickle.Unpickler):
    """Resolve NumPy's module rename without changing global imports."""

    def find_class(self, module, name):
        if int(np.__version__.split(".")[0]) < 2 and (
            module == "numpy._core" or module.startswith("numpy._core.")
        ):
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


load = pickle.load
