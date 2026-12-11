"""Compare learned PSFs of several runs on the same data (no ground truth).

    python compare_real.py OUT.png RUN.h5:label ...
Prints Zernike coefficients (rad, OSA), blur sigma and emitter counts, pairwise Zernike rms
and I_model differences; OUT.png: PSF model of every run at several z, and each run minus the first.
"""
import sys, json
from pathlib import Path
import numpy as np
import h5py
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from psflearning.learning import utilities as im

out = sys.argv[1]
runs = [(a.rsplit(':', 1)[0], a.rsplit(':', 1)[1]) for a in sys.argv[2:]]
osa = lambda n, m: (n * (n + 2) + m) // 2
Z, I, lines = {}, {}, []
for path, label in runs:
    f = h5py.File(path, 'r')
    P = json.loads(f.attrs['params'])
    nl = P['option']['model']['zernike_nl']
    idx = np.array([int(im.nl2noll(n, l)) - 1 for n, l in nl])
    Z[label] = dict(zip([osa(n, l) for n, l in nl], f['res/zernike_coeff'][()][1, idx]))
    Im = f['res/I_model'][()]
    I[label] = Im / Im.sum(axis=(1, 2), keepdims=True)
    n = len(f['res/intensity'][()]) if 'res/intensity' in f else len(f['res/pos'][()])
    lines.append(f"{label:28s} sigma {np.round(np.ravel(f['res/sigma'][()]), 3)}, {n} emitters")
modes = sorted({m for z in Z.values() for m, v in z.items()})
show = [m for m in modes if max(abs(z.get(m, 0)) for z in Z.values()) > 0.02]
lines.append(f"{'OSA':28s}" + ''.join(f'{m:>8d}' for m in show))
for label, z in Z.items():
    lines.append(f'{label:28s}' + ''.join(f'{z.get(m, 0):+8.3f}' for m in show))
labels = list(Z)
lines.append('')
for i in range(len(labels)):
    for j in range(i + 1, len(labels)):
        a, b = labels[i], labels[j]
        dz = np.sqrt(np.mean([(Z[a].get(m, 0) - Z[b].get(m, 0)) ** 2 for m in modes]))
        di = np.linalg.norm(I[a] - I[b]) / np.linalg.norm(I[b])
        lines.append(f'{a} vs {b}: Zernike rms diff {dz:.4f} rad, I_model diff {100 * di:.1f}%')
txt = '\n'.join(lines)
print(txt)
Path(out).with_suffix('.txt').write_text(txt + '\n')

zrel = np.arange(-800, 801, 200)
planes = np.round((1000 + zrel) / 50).astype(int)
ref = labels[0]
rows = [(l, I[l][planes], False) for l in labels] + [(f'{l} - {ref}', I[l][planes] - I[ref][planes], True) for l in labels[1:]]
fig, ax = plt.subplots(len(rows), len(planes), figsize=(1.5 * len(planes) + 1.8, 1.55 * len(rows) + 0.5))
for r, (lab, imgs, diff) in enumerate(rows):
    for c in range(len(planes)):
        a = ax[r, c]
        v = I[ref][planes[c]].max()
        if diff:
            a.imshow(imgs[c], cmap='RdBu_r', vmin=-0.25 * v, vmax=0.25 * v)
        else:
            a.imshow(imgs[c], cmap='inferno', vmin=0, vmax=v)
        a.set_xticks([]); a.set_yticks([])
        if r == 0:
            a.set_title(f'z = {zrel[c]:+d} nm', fontsize=9)
        if c == 0:
            a.set_ylabel(lab, rotation=0, ha='right', va='center', fontsize=9)
fig.suptitle('PSF models (each z normalized; difference rows: colour range +-25% of the first run\'s peak)', fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=110)
print('wrote', out)
