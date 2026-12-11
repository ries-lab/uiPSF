"""uiPSF result figures (as in the demo notebooks) saved as PNG.

    python make_figures.py RESULT.h5 OUTDIR [TITLE]
Writes OUTDIR/learned_param.png (showlearnedparam_insitu) and OUTDIR/psf_vs_data.png
(showpsfvsdata_insitu: rows of data and PSF model per z).
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from psflearning import io
from psflearning import makeplots as mp

res, out = sys.argv[1], Path(sys.argv[2])
title = sys.argv[3] if len(sys.argv) > 3 else ''
f, p = io.h5.load(res)
saved = []


def save_open(name):
    nums = plt.get_fignums()
    for i, num in enumerate(nums):
        fig = plt.figure(num)
        if title:
            fig.suptitle(title, fontsize=10, y=1.02)
        path = out / (f'{name}.png' if len(nums) == 1 else f'{name}_{i}.png')
        fig.savefig(path, dpi=110, bbox_inches='tight')
        saved.append(path)
    plt.close('all')


plt.show = lambda *a, **k: None
mp.showlearnedparam_insitu(f, p)
save_open('learned_param')
mp.showpsfvsdata_insitu(f, p)
save_open('psf_vs_data')
for s in saved:
    print('wrote', s)
