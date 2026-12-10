from pathlib import Path
from typing import Union

from omegaconf import OmegaConf, DictConfig

from dotted_dict import DottedDict
import h5py

def _todict(group):
    """Recursively read an h5py group into nested dicts of numpy arrays
    (replaces hdfdict.load(f, lazy=False), which does not work with NumPy 2)."""
    out = {}
    for k, v in group.items():
        out[k] = _todict(v) if isinstance(v, h5py.Group) else v[()]
    return out


def load(path: Union[str, Path]) -> DictConfig:
    f = h5py.File(path, 'r')
    res = DottedDict(_todict(f))
    params = OmegaConf.create(f.attrs['params'])
    return res, params
