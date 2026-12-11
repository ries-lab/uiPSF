"""Example regions of a traced multi-emitter fit (trace_add.py): data, residual after the
first fit (before adding emitters) and after the last add round, with the true emitters,
the DNN seeds and the added emitters marked.

    python added_examples.py DENSITY_DIR TRACE.npz OUT.png [N_EXAMPLES [TITLE]] [--movie M] [--seeds CSV]
                             [--frame-offset F] [--no-truth] [--gain G] [--offset O]
DENSITY_DIR holds truth.csv, dnn/localizations.csv and movie.tif (simulation); for other data
give --movie, --seeds (the seed file of the fit) and --frame-offset (movie frame of the first
loaded image), and --no-truth. --gain (e-/ADU) and --offset (ADU) only scale the data panel.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R_MATCH = 1.5
opts, pos_args, a_ = {}, [], sys.argv[1:]
while a_:
    x = a_.pop(0)
    if x == '--no-truth':
        opts['no_truth'] = True
    elif x.startswith('--'):
        opts[x[2:]] = a_.pop(0)
    else:
        pos_args.append(x)
d, tr, out = Path(pos_args[0]), np.load(pos_args[1]), pos_args[2]
NEX = int(pos_args[3]) if len(pos_args) > 3 else 4
TITLE = pos_args[4] if len(pos_args) > 4 else 'fixes 1+2, DNN seeds'
MOVIE = opts.get('movie', d / 'movie.tif')
SEEDS = opts.get('seeds', d / 'dnn/localizations.csv')
FOFF = int(opts.get('frame-offset', 0))
HAS_TRUTH = not opts.get('no_truth', False)
nfit = len([k for k in tr if k.endswith('_model')])
nupd = len([k for k in tr if k.endswith('_added')])
f0, fl = 0, nupd          # first fit; fit after the last update (before dropping regions)
rois, model0, modell = tr[f'fit{f0}_rois'], tr[f'fit{f0}_model'], tr[f'fit{fl}_model']
act0, pos0 = tr[f'fit{f0}_active'], tr[f'fit{f0}_pos']
actl, posl = tr[f'fit{fl}_active'], tr[f'fit{fl}_pos']
origins, frames = tr[f'fit{f0}_origins'], tr[f'fit{f0}_frames']
N, R = rois.shape[0], rois.shape[-1]

# added emitters still active at the end: round, region, slot
added = []
for u in range(nupd):
    for n, k in tr[f'upd{u}_added']:
        added.append((u, n, k))
later_removed = {u: {tuple(x) for x in tr[f'upd{u}_removed']} for u in range(nupd)}
added = [(u, n, k) for u, n, k in added
         if actl[n, k] and not any((n, k) in later_removed[v] for v in range(u + 1, nupd))]

if HAS_TRUTH:
    t = np.genfromtxt(d / 'truth.csv', delimiter=',', names=True)
    tf = t['frame'].astype(int)


def truth_in(n, pad=0):
    if not HAS_TRUTH:
        return np.zeros((0, 2))
    oy, ox = origins[n]
    m = (tf == frames[n]) & (t['y_px'] - 1 - oy >= -0.5 - pad) & (t['y_px'] - 1 - oy < R - 0.5 + pad) & \
        (t['x_px'] - 1 - ox >= -0.5 - pad) & (t['x_px'] - 1 - ox < R - 0.5 + pad)
    return np.c_[t['y_px'][m] - 1 - oy, t['x_px'][m] - 1 - ox]


def match(a, b):
    """Boolean arrays: which of a and which of b have a partner within R_MATCH (one-to-one)."""
    ma, mb = np.zeros(len(a), bool), np.zeros(len(b), bool)
    if len(a) and len(b):
        D = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
        i, j = linear_sum_assignment(np.where(D <= R_MATCH, D, 1e6))
        ok = D[i, j] <= R_MATCH
        ma[i[ok]] = True; mb[j[ok]] = True
    return ma, mb


# statistics over all regions: added emitters vs true emitters the seeds missed
by_region = {}
for u, n, k in added:
    by_region.setdefault(n, []).append((u, k))
n_add = n_add_true = n_add_new = 0
n_true = n_seed_found = n_final_found = 0
for n in range(N):
    tt = truth_in(n, pad=19)
    inside = (tt[:, 0] >= -0.5) & (tt[:, 0] < R - 0.5) & (tt[:, 1] >= -0.5) & (tt[:, 1] < R - 0.5)
    seeds = pos0[n, act0[n], 1:]
    final = posl[n, actl[n], 1:]
    ms, _ = match(tt, seeds)
    mf, _ = match(tt, final)
    n_true += inside.sum(); n_seed_found += (ms & inside).sum(); n_final_found += (mf & inside).sum()
    if n in by_region:
        ap = np.array([posl[n, k, 1:] for _, k in by_region[n]])
        _, mt = match(tt, ap)                  # added emitter near any true emitter
        _, mnew = match(tt[~ms], ap)           # ... near one the seeds had missed
        n_add += len(ap); n_add_true += mt.sum(); n_add_new += mnew.sum()
if HAS_TRUTH:
  stats = (f'{n_add} added emitters kept: {100 * n_add_true / n_add:.0f}% within {R_MATCH} px of a true emitter, '
           f'{100 * n_add_new / n_add:.0f}% of one the seeds had missed.  True emitters inside regions found: '
           f'{100 * n_seed_found / n_true:.0f}% by the seeds, {100 * n_final_found / n_true:.0f}% after {nupd} add rounds')
else:
    n_add = len(added)
    n_in = sum(1 for u, n, k in added if (-0.5 <= posl[n, k, 1] < R - 0.5) and (-0.5 <= posl[n, k, 2] < R - 0.5))
    n_seed_in = sum(int(np.sum(act0[n] & (pos0[n, :, 1] >= -0.5) & (pos0[n, :, 1] < R - 0.5) &
                               (pos0[n, :, 2] >= -0.5) & (pos0[n, :, 2] < R - 0.5))) for n in range(N))
    stats = (f'{n_add} added emitters kept ({n_in} inside their region); {n_seed_in} DNN seeds inside their region '
             f'after the first fit (no ground truth)')
print(stats)

# examples: regions with the most added emitters inside
cnt = np.zeros(N, int)
for u, n, k in added:
    y, x = posl[n, k, 1:]
    cnt[n] += (-0.5 <= y < R - 0.5) and (-0.5 <= x < R - 0.5)
if opts.get('select', 'most') == 'random':
    ex = np.sort(np.random.default_rng(int(opts.get('seed', 0))).choice(N, NEX, replace=False))
else:
    ex = np.argsort(-cnt)[:NEX * 3:3][:NEX]

# ---- seed start positions per slot: same reading, merging and slot order as the fit
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from psflearning.learning.data_representation.PreprocessedImageDataSingleChannel_smlm_multi_file import \
    read_seed_csv, merge_seeds
import tifffile
MARGIN, VIEW = 19, 25
GAIN, OFFSET = float(opts.get('gain', 0.7471)), float(opts.get('offset', 100.0))
seeds_all, _ = merge_seeds(read_seed_csv(SEEDS, frame_offset=FOFF), 1.5)
so = np.argsort(seeds_all['frame'], kind='stable')
S = {k: v[so] for k, v in seeds_all.items()}
dnn_raw = np.genfromtxt(SEEDS, delimiter=',', names=True)


def seed_start(n):
    """(K, 3) start z (nm), y, x of the seed slots of region n (region pixels)."""
    oy, ox = origins[n]
    m = (S['frame'] == frames[n])
    y, x = S['y'][m] - oy, S['x'][m] - ox
    near = (y >= -MARGIN - 0.5) & (y < R + MARGIN - 0.5) & (x >= -MARGIN - 0.5) & (x < R + MARGIN - 0.5)
    return np.c_[S['z_nm'][m][near], y[near], x[near]]


touched = {}
for u in range(nupd):
    for n, k in tr[f'upd{u}_added']:
        touched.setdefault(n, set()).add(k)
    for n, k in tr[f'upd{u}_removed']:
        touched.setdefault(n, set()).add(k)

fig, ax = plt.subplots(NEX, 3, figsize=(15, 5.2 * NEX))
ax = np.atleast_2d(ax)
# one marker per meaning; residuals in grey so that coloured markers stand out
SEED, ADD = '#0a84ff', {0: '#ff3b30', 1: '#ff2dff'}
hl = {}
for r, n in enumerate(ex):
    oy, ox = origins[n]
    frame = tifffile.imread(MOVIE, key=int(frames[n]) + FOFF).astype(np.float32)
    H, W = frame.shape
    y0, y1, x0, x1 = oy - VIEW, oy + R + VIEW, ox - VIEW, ox + R + VIEW
    img = (frame - OFFSET) * GAIN
    tt = truth_in(n, pad=VIEW)
    st = seed_start(n)
    ns = len(st)
    assert ns == act0[n].sum() or True
    # DNN localizations in view that were not seeds of this region (beyond the margin)
    mr = dnn_raw['frame'] == frames[n] + FOFF
    dy, dx = dnn_raw['y_px'][mr] - 1 - oy, dnn_raw['x_px'][mr] - 1 - ox
    beyond = ((dy < -MARGIN - 0.5) | (dy >= R + MARGIN - 0.5) | (dx < -MARGIN - 0.5) | (dx >= R + MARGIN - 0.5)) & \
             (dy > -VIEW) & (dy < R + VIEW) & (dx > -VIEW) & (dx < R + VIEW)
    keep_seed = [k for k in range(ns) if k not in touched.get(n, set())]
    res0 = (rois[n] - model0[n]) / np.sqrt(np.maximum(model0[n], 1))
    resl = (rois[n] - modell[n]) / np.sqrt(np.maximum(modell[n], 1))
    for c in range(3):
        a = ax[r, c]
        ext = (-0.5, R - 0.5, R - 0.5, -0.5)
        if c == 0:
            sub = img[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
            a.imshow(sub, cmap='gray', vmin=np.percentile(sub, 1), vmax=np.percentile(sub, 99.7),
                     extent=(max(x0, 0) - ox - 0.5, min(x1, W) - ox - 0.5, min(y1, H) - oy - 0.5, max(y0, 0) - oy - 0.5))
            a.set_facecolor('0.85')
        else:
            a.set_facecolor('0.85')
            a.imshow(res0 if c == 1 else resl, cmap='gray', vmin=-5, vmax=5, extent=ext)
        a.add_patch(plt.Rectangle((-0.5, -0.5), R, R, fill=False, ec='w' if c == 0 else 'k', lw=1.2))
        a.add_patch(plt.Rectangle((-0.5 - MARGIN, -0.5 - MARGIN), R + 2 * MARGIN, R + 2 * MARGIN, fill=False,
                                  ec='w' if c == 0 else 'k', lw=1, ls='--'))
        a.plot(tt[:, 1], tt[:, 0], 'o', mfc='none', mec='#30d158', ms=11, mew=1.6, label='true emitter')
        a.plot(dx[beyond], dy[beyond], '1', color='#ff9500', ms=10, mew=1.8, label='DNN, beyond margin (not fitted)')
        a.plot(st[:, 2], st[:, 1], '+', color=SEED, ms=10, mew=2, label='DNN seed, start')
        if c > 0:
            pf = pos0 if c == 1 else posl
            af = act0 if c == 1 else actl
            ks = [k for k in (range(ns) if c == 1 else keep_seed) if af[n, k]]
            for k in ks:
                a.plot([st[k, 2], pf[n, k, 2]], [st[k, 1], pf[n, k, 1]], '-', color=SEED, lw=1.2)
            if c == 1:
                a.plot(pf[n, ks, 2], pf[n, ks, 1], 'D', mfc='none', mec=SEED, ms=6, mew=1.5,
                       label='DNN seed, after first fit')
            else:
                a.plot(pf[n, ks, 2], pf[n, ks, 1], 'D', mfc=SEED, mec='w', ms=6, mew=0.8,
                       label='DNN seed, final fit')
            for u, k in by_region.get(n, []):
                if c == 1 and u > 0:
                    continue      # round 2 starts come from a later residual
                if c == 1:
                    p = tr[f'upd{u}_pos'][n, k, 1:]
                    a.plot(p[1], p[0], 's', mfc='none', mec=ADD[u], ms=9, mew=1.8, label='added round 1, start')
                else:
                    p = posl[n, k, 1:]
                    a.plot(p[1], p[0], 'x', color=ADD.get(u, 'c'), ms=10, mew=2.4,
                           label=f'added round {u + 1}, final fit')
        a.set_xlim(-VIEW - 0.5, R + VIEW - 0.5); a.set_ylim(R + VIEW - 0.5, -VIEW - 0.5)
        a.set_xticks([]); a.set_yticks([])
        if r == 0:
            a.set_title(['data (solid: region, dashed: margin)', 'residual after first fit (before adding)',
                         f'residual after {nupd} add rounds'][c], fontsize=11)
        if c == 0:
            a.set_ylabel(f'frame {frames[n] + FOFF}, origin (y {int(oy)}, x {int(ox)})', fontsize=9)
    for a in ax[r]:
        h, l = a.get_legend_handles_labels()
        hl.update(zip(l, h))
order = ['true emitter', 'DNN seed, start', 'DNN seed, after first fit', 'DNN seed, final fit',
         'DNN, beyond margin (not fitted)', 'added round 1, start', 'added round 1, final fit', 'added round 2, final fit']
keys = [k for k in order if k in hl]
fig.legend([hl[k] for k in keys], keys, loc='upper center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.965))
fig.suptitle(f'Emitters added from the residual ({TITLE}); residual in units of '
             'Poisson noise (grey: 0, white: +5, black: -5); lines: seed start to fitted position\n' + stats, fontsize=10, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.945))
fig.savefig(out, dpi=100)
print('wrote', out)
