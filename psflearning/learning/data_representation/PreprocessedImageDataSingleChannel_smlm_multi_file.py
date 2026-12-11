"""
Regions with several emitters for in-situ PSF learning (PSFtype insitu_zernike_multi).

Frames are tiled into square regions. Every seed localization (e.g. from the
dnn_smlm_init network) inside a region is fitted there, together with seeds just
outside it (within the PSF half-width) whose light reaches into the region.
"""
import numpy as np

from .PreprocessedImageDataInterface_file import PreprocessedImageDataInterface


def read_seed_csv(path, frame_offset=0, min_probability=0.0):
    """Seeds from a localizations.csv written by dnn_smlm_init dev/run_real.py.

    Returns a dict of 1D arrays: frame (index into the loaded images), y, x
    (pixels, 0-based: pixel k covers [k - 0.5, k + 0.5]), z_nm (relative to
    the focal plane of the unaberrated PSF) and photons.
    """
    a = np.genfromtxt(path, delimiter=',', names=True)
    a = np.atleast_1d(a)
    keep = np.ones(len(a), bool)
    if 'probability' in a.dtype.names:
        keep &= a['probability'] >= min_probability
    a = a[keep]
    return dict(frame=a['frame'].astype(np.int64) - int(frame_offset),
                y=a['y_px'].astype(np.float64) - 1.0,     # 1-based pixel centres -> 0-based
                x=a['x_px'].astype(np.float64) - 1.0,
                z_nm=a['z_nm'].astype(np.float64),
                photons=a['photons'].astype(np.float64))


def merge_seeds(seeds, distance):
    """Merge seeds of the same frame closer than `distance` pixels (chains included)
    into one: photon-weighted y, x and z, photons summed. Returns (seeds, n_merged)
    where n_merged is the number of seeds removed."""
    if not distance or distance <= 0 or len(seeds['frame']) == 0:
        return seeds, 0
    from scipy.spatial import cKDTree
    f, y, x = seeds['frame'], seeds['y'], seeds['x']
    n = len(f)
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(f, kind='stable')
    bounds = np.searchsorted(f[order], np.unique(f), side='left')
    bounds = np.append(bounds, n)
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        idx = order[s0:s1]
        if len(idx) < 2:
            continue
        for a, b in cKDTree(np.c_[y[idx], x[idx]]).query_pairs(distance):
            ra, rb = root(idx[a]), root(idx[b])
            if ra != rb:
                parent[rb] = ra
    roots = np.array([root(i) for i in range(n)])
    labels, inv = np.unique(roots, return_inverse=True)
    if len(labels) == n:
        return seeds, 0
    w = np.maximum(seeds['photons'], 1e-6)
    sw = np.bincount(inv, w)
    out = dict(frame=np.zeros(len(labels), np.int64))
    out['frame'][inv] = f
    for k in ('y', 'x', 'z_nm'):
        out[k] = np.bincount(inv, w*seeds[k])/sw
    out['photons'] = np.bincount(inv, seeds['photons'])
    return out, n-len(labels)


def tile_origins(size, region):
    """Origins of regions covering 0..size-1; the last one is aligned to the edge
    (neighbouring regions may overlap by a few pixels)."""
    if size <= region:
        return np.array([0])
    n = int(np.ceil(size / region))
    return np.round(np.linspace(0, size - region, n)).astype(np.int64)


class PreprocessedImageDataSingleChannel_smlm_multi(PreprocessedImageDataInterface):
    """
    Single-channel SMLM data cut into regions with up to `max_emitters` emitters each.

    After process():
      rois     (N, R, R) region images (photons, minus the global offset)
      centers  (N, 2) region origins (y, x) in the image, top-left pixel
      frames   (N,) frame index of each region
      seeds    (N, K, 3) seed z (nm), y, x (pixels, relative to the region origin)
      seed_photons (N, K)
      active   (N, K) bool, False for unused emitter slots
      patch_size   side of the patch on which each emitter's PSF is computed
      model_size   side of the saved PSF model (I_model), centre crop of the patch
    """
    def __init__(self, images) -> None:
        self.images = np.asarray(images, dtype=np.float32)
        if self.images.ndim != 3:
            raise ValueError("Input needs to have 3 dimensions: images, y, x.")
        self.rois = []
        self.centers = []
        self.frames = []
        self.rois_available = False
        self.skew_const = None
        return

    def process(self, seeds, region_size=64, max_emitters=8, patch_size=23, margin=None,
                max_regions=1000, zbins=21, max_per_zbin=None, model_size=None, pixelsize_x=None,
                pixelsize_y=None, pixelsize_z=None, seed=0, plot=False):
        """
        Tile every frame into region_size x region_size regions and keep those with
        at least one seed inside and at most max_emitters seeds within the region
        plus `margin` pixels (default: patch_size // 2). Of these, up to max_regions
        are chosen at random, preferring regions whose seeds fill z bins (zbins
        bins over the seed z range, at most max_per_zbin emitters each) so that
        the selected emitters cover z evenly.
        """
        T, H, W = self.images.shape
        R = int(region_size)
        if R > H or R > W:
            raise ValueError(f"region_size {R} is larger than the image {H}x{W}")
        if patch_size % 2 == 0:
            raise ValueError("patch_size must be odd")
        mg = patch_size // 2 if margin is None else int(margin)

        f, y, x, z, ph = (seeds['frame'], seeds['y'], seeds['x'], seeds['z_nm'], seeds['photons'])
        ok = (f >= 0) & (f < T)
        f, y, x, z, ph = f[ok], y[ok], x[ok], z[ok], ph[ok]
        order = np.argsort(f, kind='stable')
        f, y, x, z, ph = f[order], y[order], x[order], z[order], ph[order]
        bounds = np.searchsorted(f, np.arange(T + 1))

        oys, oxs = tile_origins(H, R), tile_origins(W, R)
        cand = []       # (frame, oy, ox, seed indices of all emitters, indices inside)
        n_dense = 0
        for t in range(T):
            s0, s1 = bounds[t], bounds[t + 1]
            if s0 == s1:
                continue
            yt, xt = y[s0:s1], x[s0:s1]
            for oy in oys:
                for ox in oxs:
                    near = (yt >= oy - mg - 0.5) & (yt < oy + R + mg - 0.5) & \
                           (xt >= ox - mg - 0.5) & (xt < ox + R + mg - 0.5)
                    inside = (yt >= oy - 0.5) & (yt < oy + R - 0.5) & \
                             (xt >= ox - 0.5) & (xt < ox + R - 0.5)
                    if not inside.any():
                        continue
                    if near.sum() > max_emitters:
                        n_dense += 1
                        continue
                    cand.append((t, oy, ox, s0 + np.nonzero(near)[0], s0 + np.nonzero(inside)[0]))
        if not cand:
            raise RuntimeError('no region with seeds found: check the seed file and frame offset')

        # z-balanced random selection
        rng = np.random.default_rng(seed)
        edges = np.linspace(z.min(), z.max() + 1e-6, zbins + 1)
        zbin = np.clip(np.digitize(z, edges) - 1, 0, zbins - 1)
        if max_per_zbin is None:
            nin = np.mean([len(c[4]) for c in cand])
            max_per_zbin = int(np.ceil(max_regions * nin / zbins))
        count = np.zeros(zbins, np.int64)
        chosen = []
        for i in rng.permutation(len(cand)):
            bins = zbin[cand[i][4]]
            if np.any(count[bins] < max_per_zbin):
                chosen.append(i)
                np.add.at(count, bins, 1)
                if len(chosen) >= max_regions:
                    break
        chosen.sort()

        N, K = len(chosen), int(max_emitters)
        rois = np.zeros((N, R, R), np.float32)
        centers = np.zeros((N, 2), np.int64)
        frames = np.zeros(N, np.int64)
        sd = np.zeros((N, K, 3), np.float32)
        sp = np.zeros((N, K), np.float32)
        active = np.zeros((N, K), bool)
        for n, i in enumerate(chosen):
            t, oy, ox, idx, _ = cand[i]
            rois[n] = self.images[t, oy:oy + R, ox:ox + R]
            centers[n] = (oy, ox)
            frames[n] = t
            k = len(idx)
            sd[n, :k, 0] = z[idx]
            sd[n, :k, 1] = y[idx] - oy
            sd[n, :k, 2] = x[idx] - ox
            sp[n, :k] = ph[idx]
            active[n, :k] = True

        self.offset = min(float(np.quantile(rois, 1e-3)), 0.0)
        self.rois = rois - self.offset
        self.centers = centers
        self.frames = frames
        self.seeds = sd
        self.seed_photons = sp
        self.active = active
        self.patch_size = int(patch_size)
        self.model_size = int(patch_size if model_size is None else model_size)
        self.region_size = R
        self.margin = mg
        self.pixelsize_x = pixelsize_x
        self.pixelsize_y = pixelsize_x if pixelsize_y is None else pixelsize_y
        self.pixelsize_z = pixelsize_z
        self.image_size = self.images.shape
        self.centers_all = centers
        self.rois_available = True
        self.alldata = dict(rois=self.rois, centers=centers, frames=frames, seeds=sd,
                            seed_photons=sp, active=active)
        n_em = active.sum(axis=1)
        print(f"regions: {len(cand)} candidates ({n_dense} skipped with > {K} emitters), "
              f"{N} selected, {active.sum()} emitters "
              f"(per region: median {np.median(n_em):.0f}, max {n_em.max()})")
        return

    def subset(self, mask):
        """Keep only the regions where mask is True."""
        mask = np.asarray(mask, bool)
        for name in ('rois', 'centers', 'frames', 'seeds', 'seed_photons', 'active'):
            setattr(self, name, getattr(self, name)[mask])

    def resetdata(self):
        for k, v in self.alldata.items():
            setattr(self, k, v)

    def get_image_data(self):
        if self.rois_available:
            return self.images, self.rois, self.centers, self.frames
        raise RuntimeError("call process() first")
