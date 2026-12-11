"""Run a multi-emitter fit and record every intermediate fit (model images, emitter positions,
active slots) and the emitters each update added or removed, for added_examples.py.

    python trace_add.py DATADIR OUTDIR SEEDS.csv ZERNIKE.json [key=value ...]
runs run_insitu_multi.py (next to this file) with these arguments; set TRACE_SCRIPT to run
another script taking DATADIR OUTDIR first. Writes OUTDIR/trace.npz next to the usual result.
"""
import os, sys, runpy
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from psflearning.learning.fitters.Fitter_file import Fitter
from psflearning.learning.psfs.PSFZernikeBased_vector_smlm_multi_file import PSFZernikeBased_vector_smlm_multi as M

rec = dict(fits=[], updates=[])
_learn, _update = Fitter.learn_psf, M.update_emitters


def learn(self, variables=None, start_time=None):
    out = _learn(self, variables, start_time)
    p = self.psf
    raw = out[0][-1]
    rec['fits'].append(dict(model=self.forward_images.astype(np.float32), rois=self.rois.astype(np.float32),
                            active=p.active.copy(), pos=np.asarray(raw[0]) * p.weight[2],
                            I=np.asarray(raw[2]).reshape(p.active.shape) * p.weight[0],
                            origins=np.asarray(p.data.centers).copy(), frames=np.asarray(p.data.frames).copy()))
    return out


def update(self, *a, **k):
    out = _update(self, *a, **k)
    rec['updates'].append(dict(added=self.last_update['added'], removed=self.last_update['removed'],
                               pos=np.asarray(out[0][0]) * self.weight[2]))
    return out


Fitter.learn_psf, M.update_emitters = learn, update
outdir = sys.argv[2]
script = os.environ.get('TRACE_SCRIPT', str(Path(__file__).resolve().parent / 'run_insitu_multi.py'))
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name='__main__')

flat = {}
for i, f in enumerate(rec['fits']):
    for k, v in f.items():
        flat[f'fit{i}_{k}'] = v
for i, u in enumerate(rec['updates']):
    for k, v in u.items():
        flat[f'upd{i}_{k}'] = v
np.savez_compressed(outdir + '/trace.npz', **flat)
print('wrote', outdir + '/trace.npz', f"({len(rec['fits'])} fits, {len(rec['updates'])} updates)")
