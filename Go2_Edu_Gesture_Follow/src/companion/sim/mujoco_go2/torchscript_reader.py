"""Read the weights of a TorchScript (.pt) file WITHOUT PyTorch.

A TorchScript file is a zip: `data.pkl` (a pickle describing the modules) plus raw
tensor storages in `data/<n>`. We unpickle with stand-in classes and turn every tensor
into a numpy array. This works for plain float32 parameter tensors (Linear layers),
which is all the himloco policy contains.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path

import numpy as np


class _Module:
    """Stand-in for any __torch__.* module class: just keeps its attributes."""

    def __init__(self, *args, **kwargs) -> None:
        self.__dict__["_attrs"] = {}

    def __setstate__(self, state: dict) -> None:
        self.__dict__["_attrs"] = state


class _FloatStorage:
    """Marker for torch.FloatStorage in persistent ids."""


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    arr = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * storage.itemsize for s in stride)
    )
    return np.array(arr, dtype=np.float32)  # copy, contiguous


class _Unpickler(pickle.Unpickler):
    def __init__(self, data: bytes, zf: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(io.BytesIO(data))
        self._zf, self._prefix = zf, prefix

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name == "FloatStorage":
            return _FloatStorage
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict

            return OrderedDict
        if module.startswith("__torch__"):
            return _Module
        raise pickle.UnpicklingError(f"unsupported class {module}.{name}")

    def persistent_load(self, pid):
        kind, storage_type, key, _location, _numel = pid
        if kind != "storage" or storage_type is not _FloatStorage:
            raise pickle.UnpicklingError(f"unsupported storage {pid!r}")
        raw = self._zf.read(f"{self._prefix}/data/{key}")
        return np.frombuffer(raw, dtype="<f4")


def _collect(module: _Module, prefix: str, out: dict[str, np.ndarray]) -> None:
    for name, value in module._attrs.items():
        key = f"{prefix}{name}"
        if isinstance(value, np.ndarray):
            out[key] = value
        elif isinstance(value, _Module):
            _collect(value, key + ".", out)


def read_weights(path: Path) -> dict[str, np.ndarray]:
    """Return {"actor.0.weight": array, ...} for every tensor in a TorchScript file."""
    with zipfile.ZipFile(path) as zf:
        pkl = next(n for n in zf.namelist() if n.endswith("/data.pkl"))
        prefix = pkl.rsplit("/", 1)[0]
        root = _Unpickler(zf.read(pkl), zf, prefix).load()
    out: dict[str, np.ndarray] = {}
    _collect(root, "", out)
    return out
