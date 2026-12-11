"""
In-situ vectorial Zernike PSF learning from regions with several emitters.

Same pupil model as PSFZernikeBased_vector_smlm. Each emitter's PSF is computed
on a small patch (patch_size camera pixels, chirp-z transform), shifted to its
sub-pixel position by a phase ramp and added into the region at its nearest
pixel. Each region has a background plane (offset, y slope, x slope).

Variables (per region n, emitter slot k):
  pos (N, K, 3)  z (z pixels, as in the single-emitter class), y, x (pixels,
                 relative to the region's top-left pixel)
  bg  (N, 3, 1, 1)  background offset, y slope and x slope (photons/pixel at
                 the region edge, coordinates scaled to [-1, 1])
  I   (N, K, 1, 1)  photons
  Zcoeff, sigma, stagepos, stagetilt  shared, as in the single-emitter class.
Unused slots (data.active False) are not rendered.
"""
from types import SimpleNamespace

import numpy as np
import torch

from .PSFZernikeBased_vector_smlm_file import PSFZernikeBased_vector_smlm
from ..loss_functions import mse_real_zernike_smlm_multi
from .. import utilities as im


class PSFZernikeBased_vector_smlm_multi(PSFZernikeBased_vector_smlm):

    def __init__(self, options=None) -> None:
        super().__init__(options)
        self.default_loss_func = mse_real_zernike_smlm_multi
        self.seed_zernike = None      # optional (2, Nzk) [magnitude; phase] initial Zernike, Noll order
        self.seed_z_scale = 1.0       # seed z (nm) is multiplied by this
        self.render_chunk = 4096      # emitters per chunk when rendering without gradients
        self.margin_photons = 'seed'  # initial photons of emitters > 2 px outside the region: 'seed' or 'linear'
        self.max_shift = None         # y, x of each emitter stay within this (pixels) of its start; None: free
        self.bound_added = True       # also bound emitters added by update_emitters (else only the seeds)
        self.search_margin = 0        # update_emitters looks for residual peaks this far outside the region too

    # ------------------------------------------------------------------ setup
    def calpupilfield(self, fieldtype='vector', Nz=None, datatype='bead'):
        """As in PSFInterface, but on a patch_size x patch_size grid instead of the roi size."""
        data = self.data
        P = data.patch_size
        self.data = SimpleNamespace(rois=np.zeros((1, P, P), np.float32),
                                    pixelsize_x=data.pixelsize_x, pixelsize_y=data.pixelsize_y,
                                    pixelsize_z=data.pixelsize_z)
        try:
            super().calpupilfield(fieldtype, Nz, datatype)
        finally:
            self.data = data

    def _focus(self, Nz):
        """z (z pixels) of the sharpest plane of the unaberrated PSF over the current Zrange."""
        init_sigma = np.ones((2,), dtype=np.float32)*self.options.model.blur_sigma*np.pi
        zc = np.zeros((2, self.Zk.shape[0], 1, 1), dtype=np.float32)
        zc[0, 0, 0, 0] = 1
        I0, _ = self.genpsfmodel(init_sigma, zc)
        return float(np.real(self.Zrange[np.argmax(np.max(I0, axis=(-1, -2))), 0, 0]))

    def calc_initials(self, data, start_time=None):
        options = self.options
        self.data = data
        _, rois, origins, frames = data.get_image_data()
        pz = data.pixelsize_z
        self.stagepos = options.insitu.stage_pos/pz
        Nz = np.int32(options.insitu.z_range/pz+1)
        self.estzoffset(Nz)
        self.Zrange -= self.Zrange[0]-self.Zoffset
        zfocus = self._focus(Nz)

        Nzk = self.Zk.shape[0]
        if hasattr(self, 'initzcoeff'):
            init_Zcoeff = self.initzcoeff[:, 0:Nzk].reshape((2, Nzk, 1, 1)).astype(np.float32)
        elif self.seed_zernike is not None:
            init_Zcoeff = np.asarray(self.seed_zernike, np.float32)[:, 0:Nzk].reshape((2, Nzk, 1, 1)).copy()
            init_Zcoeff[0, 0] = 1
        else:
            init_Zcoeff = np.zeros((2, Nzk, 1, 1), dtype=np.float32)
            init_Zcoeff[0, 0, 0, 0] = 1
            if options.insitu.zernike_index:
                init_Zcoeff[1, options.insitu.zernike_index, 0, 0] = options.insitu.zernike_coeff

        self.n_max_mag = 0 if options.model.const_pupilmag else 100
        if options.model.zernike_nl:
            self.noll_index = np.array([im.nl2noll(n, l) for n, l in options.model.zernike_nl], np.int32)-1

        self.active = np.asarray(data.active, bool)
        self.origins = np.asarray(origins, np.float32)
        N, K = self.active.shape
        R = rois.shape[-1]
        self.region_size = R
        self.canvas_margin = data.patch_size
        yy, xx = np.meshgrid(np.linspace(-1, 1, R), np.linspace(-1, 1, R), indexing='ij')
        self.plane_y = yy.astype(np.float32)
        self.plane_x = xx.astype(np.float32)

        pos = np.zeros((N, K, 3), np.float32)
        pos[..., 0] = zfocus + self.seed_z_scale*data.seeds[..., 0]/(pz*1000)
        pos[..., 1:] = data.seeds[..., 1:]
        pos[~self.active] = (zfocus, R/2, R/2)
        self.anchor = pos[..., 1:].copy()               # start y, x of each emitter (bounds of max_shift)
        self.anchor[~self.active] = np.nan
        # where each emitter comes from: 0 seed, r added in update round r, -1 unused slot
        self.source = np.where(self.active, 0, -1).astype(np.int8)
        self.n_updates = 0

        sigma = np.ones((2,), np.float32)*options.model.blur_sigma*np.pi
        self.init_sigma = sigma
        stagetilt = np.zeros((2, 1, 1), dtype=np.float32)
        stagetilt[-1] = options.insitu.stage_tilt[-1]/pz/1e3
        stagetilt[-2] = options.insitu.stage_tilt[-2]/pz/1e3
        self.init_stagetilt = stagetilt
        self.zweight = np.ones((N, K), np.float32)

        # photons and background plane: linear least squares with the initial PSF
        self.weight = np.ones(7, np.float32)
        self.init_stagepos = np.ones((1,), np.float32)*self.stagepos
        I0, bg0 = self._linear_init(pos, init_Zcoeff, sigma, rois)
        if self.margin_photons == 'seed' and hasattr(data, 'seed_photons'):
            # little of their light is in the region: least squares leaves them at the floor
            far = self.active & (self.outside_distance(pos) > 2) & (data.seed_photons > 0)
            I0[far] = data.seed_photons[far]
        I0[~self.active] = np.median(I0[self.active])
        self.zfocus = zfocus

        wI = np.lib.scimath.sqrt(np.median(I0[self.active]))
        bgmean = max(float(np.median(bg0[:, 0])), 0.1)
        weight = [wI*200, bgmean] + list(np.array([150, 1, 1, 20, 0.1])/wI*40)
        weight[6] = 1.0
        self.weight = np.array(np.real(weight), dtype=np.float32)
        self.pos_weight = self.weight[2]

        init_stagepos = np.ones((1,))*self.stagepos/self.weight[5]
        self.init_stagepos = init_stagepos.astype(np.float32)
        self.varinfo = [dict(type='Nfit', id=0), dict(type='Nfit', id=0), dict(type='Nfit', id=0),
                        dict(type='shared'), dict(type='shared'), dict(type='shared'), dict(type='shared')]
        return [(pos/self.weight[2]).astype(np.float32),
                (bg0.reshape(N, 3, 1, 1)/self.weight[1]).astype(np.float32),
                (I0.reshape(N, K, 1, 1)/self.weight[0]).astype(np.float32),
                (init_Zcoeff/self.weight[4]).astype(np.float32),
                sigma.astype(np.float32),
                self.init_stagepos,
                stagetilt], start_time

    @torch.no_grad()
    def _linear_init(self, pos, Zcoeff, sigma, rois, chunk=256):
        """Photons of each emitter and the background plane of each region that best
        fit the data (least squares) with the initial PSF at the seed positions."""
        N, K = self.active.shape
        R = self.region_size
        I0 = np.zeros((N, K), np.float32)
        bg0 = np.zeros((N, 3), np.float32)
        pupil = self._pupil(im.totensor(Zcoeff))
        sig = im.totensor(sigma)
        plane = torch.stack([torch.ones_like(self.tconst('plane_y')), self.tconst('plane_y'),
                             self.tconst('plane_x')]).reshape(3, -1)
        for s in range(0, N, chunk):
            e = min(s+chunk, N)
            act = torch.as_tensor(self.active[s:e], device=im.DEVICE)
            b, k = torch.nonzero(act, as_tuple=True)
            p = im.totensor(pos[s:e])[b, k]
            patches = self._patches(pupil, p, sig, im.totensor(self.init_stagepos), b, s)
            # one canvas per emitter slot
            cols = self._place(patches, b*K+k, p[:, 1:], (e-s)*K).reshape(e-s, K, -1)
            A = torch.cat([cols, plane.expand(e-s, 3, R*R)], dim=1)          # (n, K+3, R*R)
            y = im.totensor(rois[s:e]).reshape(e-s, -1, 1)
            AtA = A@A.transpose(1, 2)
            ridge = 1e-6*torch.diagonal(AtA, dim1=1, dim2=2).mean(dim=1).reshape(-1, 1, 1)
            AtA = AtA+ridge*torch.eye(K+3, device=AtA.device)
            sol = torch.linalg.solve(AtA, A@y)[..., 0]
            I0[s:e] = im.tonumpy(sol[:, :K])
            bg0[s:e] = im.tonumpy(sol[:, K:])
        pos_I = I0[self.active]
        floor = 0.1*np.median(pos_I[pos_I > 0]) if np.any(pos_I > 0) else 1.0
        I0 = np.maximum(I0, floor)
        return I0, bg0

    # ------------------------------------------------------------------ forward model
    def _pupil(self, Zcoeff):
        dev = im.DEVICE
        Zk = self.tconst('Zk')
        c1 = self.spherical_terms
        Nk = np.min(((self.n_max_mag+1)*(self.n_max_mag+2)//2, self.Zk.shape[0]))
        if self.options.model.symmetric_mag:
            c1 = torch.as_tensor(c1[c1 < Nk], device=dev)
            pupil_mag = torch.sum(Zk[c1]*Zcoeff[0][c1]*self.weight[4], dim=0)
        elif self.options.model.zernike_nl:
            c2 = self.noll_index
            if np.min(c2) > 0:
                c2 = np.concatenate(([0], c2))
            c2 = torch.as_tensor(c2[c2 < Nk], device=dev)
            pupil_mag = torch.sum(Zk[c2]*Zcoeff[0][c2]*self.weight[4], dim=0)
        else:
            pupil_mag = torch.sum(Zk[0:Nk]*Zcoeff[0][0:Nk]*self.weight[4], dim=0)
        pupil_mag = torch.clamp(pupil_mag, min=0.0)
        if self.options.model.zernike_nl:
            nidx = torch.as_tensor(self.noll_index, device=dev)
            pupil_phase = torch.sum(Zk[nidx]*Zcoeff[1][nidx]*self.weight[3], dim=0)
        else:
            pupil_phase = torch.sum(Zk[3:]*Zcoeff[1][3:]*self.weight[3], dim=0)
        return torch.complex(pupil_mag*torch.cos(pupil_phase), pupil_mag*torch.sin(pupil_phase)) \
            * self.tconst('aperture')*self.tconst('apoid')

    def _patches(self, pupil, p, sigma, stagepos, b, region0):
        """Unit-photon PSF patches (E, P, P) of emitters at p (E, 3) = z, y, x (region
        pixels), centred on the pixel nearest to (y, x). b: region index of each
        emitter within the batch starting at region0."""
        if self.options.insitu.var_stagepos:
            g = self.tconst('origins')[region0+b]+p[:, 1:]                      # global y, x
            tilt = self.tconst('init_stagetilt')
            stpos = stagepos*self.weight[5]+(tilt[-1, 0, 0]*g[:, 1]+tilt[-2, 0, 0]*g[:, 0])*self.weight[6]
            stpos = torch.clamp(stpos, min=0.0)
        else:
            stpos = (self.tconst('init_stagepos')*self.weight[5]).expand(p.shape[0])
        d = p[:, 1:]-torch.round(p[:, 1:]).detach()                              # sub-pixel offset
        z = im.complex_(p[:, 0].reshape(-1, 1, 1))
        st = im.complex_(stpos.reshape(-1, 1, 1))
        # a phase ramp with +s moves the PSF by -s (single-emitter convention)
        dy = im.complex_(-d[:, 0].reshape(-1, 1, 1))
        dx = im.complex_(-d[:, 1].reshape(-1, 1, 1))
        phiz = 1j*2*np.pi*(self.tconst('kz_med')*z-self.tconst('kz')*st)
        phixy = 1j*2*np.pi*(self.tconst('ky')*dy+self.tconst('kx')*dx)

        if not self.options.model.var_blur:
            sigma = im.totensor(self.init_sigma)
        filter2 = torch.exp(-2*sigma[1]*sigma[1]*self.tconst('kspace_x')-2*sigma[0]*sigma[0]*self.tconst('kspace_y'))
        filter2 = im.complex_(filter2/torch.max(filter2))
        bin = self.options.model.bin

        def render(sl):
            I_res = self._intensity(pupil*torch.exp(phiz[sl]+phixy[sl]))
            I_blur = torch.real(im.ifft2d(im.fft2d(I_res)*filter2))
            return im.binsum(I_blur, bin)

        E = p.shape[0]
        if torch.is_grad_enabled() or E <= self.render_chunk:
            return render(slice(None))
        return torch.cat([render(slice(s, s+self.render_chunk)) for s in range(0, E, self.render_chunk)])

    def _place(self, patches, target, yx, ncanvas, pad=0):
        """Add patches (E, P, P) into ncanvas region images at the pixel nearest to yx
        (E, 2, region pixels); target (E,) selects the canvas. Returns (ncanvas, R, R), or
        the region plus pad pixels on every side (pad <= canvas margin)."""
        P = patches.shape[-1]
        R = self.region_size
        m = self.canvas_margin
        C = R+2*m
        h = P//2
        lim = m-h
        a = torch.round(yx).detach().long()
        a = torch.clamp(a, min=-lim, max=R-1+lim)
        r = torch.arange(P, device=patches.device)
        rows = (a[:, 0]-h+m).reshape(-1, 1, 1)+r.reshape(1, P, 1)
        cols = (a[:, 1]-h+m).reshape(-1, 1, 1)+r.reshape(1, 1, P)
        flat = target.reshape(-1, 1, 1)*(C*C)+rows*C+cols
        canvas = torch.zeros(ncanvas*C*C, dtype=patches.dtype, device=patches.device)
        canvas = canvas.index_add(0, flat.reshape(-1), patches.reshape(-1))
        return canvas.reshape(ncanvas, C, C)[:, m-pad:m+R+pad, m-pad:m+R+pad]

    def calc_forward_images(self, variables):
        pos, bg, intensities, Zcoeff, sigma, stagepos, stagetilt = variables
        i0, i1 = self.ind
        n = i1-i0
        pupil = self._pupil(Zcoeff)
        act = self.tconst('active')[i0:i1]
        b, k = torch.nonzero(act, as_tuple=True)
        p = pos[b, k]*self.weight[2]
        patches = self._patches(pupil, p, sigma, stagepos, b, i0)
        patches = patches*(intensities[b, k]*self.weight[0])
        img = self._place(patches, b, p[:, 1:], n)
        plane = (bg[:, 0]+bg[:, 1]*self.tconst('plane_y')+bg[:, 2]*self.tconst('plane_x'))*self.weight[1]
        return img+plane

    # ------------------------------------------------------------------ results
    def postprocess(self, variables):
        positions, backgrounds, intensities, Zcoeff, sigma, stagepos, stagetilt = [np.array(v) for v in variables]
        res = [np.array(v) for v in variables]
        positions = positions*self.weight[2]
        Zcoeff[0] = Zcoeff[0]*self.weight[4]
        Zcoeff[1] = Zcoeff[1]*self.weight[3]
        stagepos = stagepos*self.weight[5]
        stagetilt = self.init_stagetilt*self.weight[6]

        b, k = np.nonzero(self.active)
        p = positions[b, k]
        gy = self.origins[b, 0]+p[:, 1]
        gx = self.origins[b, 1]+p[:, 2]
        stpos = stagepos+stagetilt[-1, 0, 0]*gx+stagetilt[-2, 0, 0]*gy
        I_patch, pupil = self.genpsfmodel(sigma, Zcoeff, np.max(stpos))
        self.I_model_patch = I_patch
        S = getattr(self.data, 'model_size', I_patch.shape[-1])
        c, h = I_patch.shape[-1]//2, S//2
        I_model = I_patch[:, c-h:c-h+S, c-h:c-h+S]
        global_positions = np.stack([p[:, 0], gy, gx], axis=1)
        self.emitter_region = b
        self.emitter_slot = k
        self.emitter_source = self.source[b, k]
        return [global_positions.astype(np.float32),
                backgrounds.reshape(-1, 3)*self.weight[1],
                intensities[b, k].reshape(-1)*self.weight[0],
                I_model,
                np.complex64(pupil),
                Zcoeff,
                sigma,
                stagepos*self.data.pixelsize_z,
                stagetilt*self.data.pixelsize_z,
                res]

    def res2dict(self, res):
        b = self.emitter_region
        return dict(pos=res[0],
                    bg=res[1],
                    intensity=res[2],
                    I_model=res[3],
                    I_model_patch=self.I_model_patch,
                    pupil=res[4],
                    zernike_coeff=np.squeeze(res[5]),
                    sigma=res[6]/np.pi,
                    stagepos=res[7],
                    stagetilt=res[8],
                    offset=np.min(res[3]),
                    zernike_polynomial=self.Zk,
                    apodization=self.apoid,
                    zoffset=self.Zoffset,
                    frames=self.data.frames[b],
                    region=b,
                    source=self.emitter_source,
                    cor=self.data.centers,
                    region_frames=self.data.frames)

    @torch.no_grad()
    def emitter_crops(self, raw_variables, rois, chunk=200):
        """Isolated data of each emitter: region data minus the fitted background plane
        and the fitted model of all other emitters, cut model_size x model_size around
        the emitter's nearest pixel and divided by its fitted photons. Pixels outside
        the region are NaN; emitters whose nearest pixel is outside the region are invalid.
        Order as in postprocess (np.nonzero(active)). Returns (crops, valid)."""
        S = getattr(self.data, 'model_size', self.data.patch_size)
        h = S//2
        R = self.region_size
        v = [im.totensor(np.asarray(x, np.float32)) for x in raw_variables]
        rois_t = im.totensor(np.asarray(rois, np.float32))
        crops, valid = [], []
        N = self.active.shape[0]
        for s in range(0, N, chunk):
            e = min(s+chunk, N)
            self.ind = [s, e]
            vv = [v[0][s:e], v[1][s:e], v[2][s:e]]+v[3:]
            full = self.calc_forward_images(vv)
            b, k = torch.nonzero(self.tconst('active')[s:e], as_tuple=True)
            E = b.shape[0]
            p = vv[0][b, k]*self.weight[2]
            I = vv[2][b, k]*self.weight[0]
            patches = self._patches(self._pupil(vv[3]), p, vv[4], vv[5], b, s)*I
            own = self._place(patches, torch.arange(E, device=b.device), p[:, 1:], E)
            clean = (rois_t[s:e][b]-(full[b]-own))/I
            clean = torch.nn.functional.pad(clean, (h, h, h, h), value=float('nan'))
            a = torch.round(p[:, 1:]).long()
            ok = (a.min(dim=1).values >= 0) & (a.max(dim=1).values <= R-1)
            a = torch.clamp(a, 0, R-1)
            r = torch.arange(S, device=b.device)
            rows = a[:, 0].reshape(-1, 1, 1)+r.reshape(1, S, 1)
            cols = a[:, 1].reshape(-1, 1, 1)+r.reshape(1, 1, S)
            c = clean[torch.arange(E, device=b.device).reshape(-1, 1, 1), rows, cols]
            crops.append(im.tonumpy(c))
            valid.append(im.tonumpy(ok))
        return np.concatenate(crops).astype(np.float32), np.concatenate(valid)

    # ------------------------------------------------------------------ emitter updates
    def outside_distance(self, pos):
        """Distance (pixels) of positions (..., 3: z, y, x in region pixels) outside the
        region, 0 inside."""
        R = self.region_size
        y, x = pos[..., 1], pos[..., 2]
        return np.maximum.reduce([np.zeros_like(y), -0.5-y, y-(R-0.5), -0.5-x, x-(R-0.5)])

    def var_bounds(self, variables):
        """Optimizer bounds: y, x of every emitter within max_shift of its start (anchor)."""
        out = [None]*len(variables)
        if not self.max_shift:
            return out
        w = self.weight[2]
        shape = np.shape(variables[0])
        lo, hi = np.full(shape, -np.inf), np.full(shape, np.inf)
        a = self.anchor
        ok = np.isfinite(a)
        lo[..., 1:][ok] = ((a-self.max_shift)/w)[ok]
        hi[..., 1:][ok] = ((a+self.max_shift)/w)[ok]
        out[0] = (lo, hi)
        return out

    @torch.no_grad()
    def _residual_ext(self, var, act, pos, I, e, chunk=100):
        """Data and model of every region plus e pixels on each side (data cut from the
        full frame, NaN outside the image; model of the given emitters and the background
        plane extended beyond the region). Returns (data, model), each (N, R+2e, R+2e)."""
        N, K = act.shape
        R = self.region_size
        S = R+2*e
        imgs = self.data.images
        T, H, W = imgs.shape
        data = np.full((N, S, S), np.nan, np.float32)
        for n in range(N):
            oy, ox = (int(v) for v in self.origins[n])
            y0, x0 = max(oy-e, 0), max(ox-e, 0)
            y1, x1 = min(oy+R+e, H), min(ox+R+e, W)
            data[n, y0-(oy-e):y1-(oy-e), x0-(ox-e):x1-(ox-e)] = imgs[self.data.frames[n], y0:y1, x0:x1]
        data -= self.data.offset
        g = (np.arange(-e, R+e, dtype=np.float32)-(R-1)/2)/((R-1)/2)
        gy, gx = (im.totensor(a) for a in np.meshgrid(g, g, indexing='ij'))
        pupil = self._pupil(im.totensor(var[3]))
        sig, stp = im.totensor(var[4]), im.totensor(var[5])
        bg = im.totensor(var[1].reshape(N, 3))*self.weight[1]
        model = np.zeros((N, S, S), np.float32)
        for s in range(0, N, chunk):
            t = min(s+chunk, N)
            b, k = (torch.as_tensor(a, device=im.DEVICE) for a in np.nonzero(act[s:t]))
            p = im.totensor(pos[s:t])[b, k]
            patches = self._patches(pupil, p, sig, stp, b, s)*im.totensor(I[s:t])[b, k].reshape(-1, 1, 1)
            img = self._place(patches, b, p[:, 1:], t-s, pad=e)
            plane = bg[s:t, 0].reshape(-1, 1, 1)+bg[s:t, 1].reshape(-1, 1, 1)*gy+bg[s:t, 2].reshape(-1, 1, 1)*gx
            model[s:t] = im.tonumpy(img+plane)
        return data, model

    def _merge(self, act, pos, I, distance, dz_nm=None):
        """Merge active emitters of a region closer than `distance` px in y, x (and less than
        dz_nm apart in z, if given): the brighter one keeps its position and the summed
        photons, the other slot is switched off. Changes act and I in place; returns the
        number of emitters removed."""
        pz = self.data.pixelsize_z*1000
        n_merged = 0
        for n in range(act.shape[0]):
            ks = np.nonzero(act[n])[0]
            if len(ks) < 2:
                continue
            p = pos[n, ks]
            close = np.hypot(p[:, None, 1]-p[None, :, 1], p[:, None, 2]-p[None, :, 2]) < distance
            if dz_nm is not None:
                close &= np.abs(p[:, None, 0]-p[None, :, 0])*pz < dz_nm
            for i, j in zip(*np.nonzero(np.triu(close, 1))):
                a, b = ks[i], ks[j]
                if not (act[n, a] and act[n, b]):
                    continue
                keep, drop = (a, b) if I[n, a] >= I[n, b] else (b, a)
                I[n, keep] += I[n, drop]
                act[n, drop] = False
                n_merged += 1
        return n_merged

    def merge_emitters(self, raw_variables, distance=0.8, dz_nm=None):
        """_merge on the raw (scaled) variables of a fit; returns (new raw variables, number merged)."""
        var = [np.array(v, np.float32).copy() for v in raw_variables]
        w = self.weight
        N, K = self.active.shape
        pos = var[0]*w[2]
        I = var[2].reshape(N, K)*w[0]
        act = self.active.copy()
        n = self._merge(act, pos, I, distance, dz_nm)
        R = self.region_size
        pos[~act] = (self.zfocus, R/2, R/2)
        I[~act] = np.median(I[act])
        self.active = act
        self.data.active = act
        self.anchor = self.anchor.copy()
        self.anchor[~act] = np.nan
        self.source = np.where(act, self.source, -1).astype(np.int8)
        var[0] = (pos/w[2]).astype(np.float32)
        var[2] = (I/w[0]).reshape(N, K, 1, 1).astype(np.float32)
        return var, n

    @torch.no_grad()
    def update_emitters(self, raw_variables, rois, model, snr=5.0, min_distance=1.0,
                        prune_fraction=0.15, merge_distance=0.8, merge_dz=None, smooth=1.5, z_step_nm=50.0):
        """Change the set of emitters after a fit; returns the new raw variables and counts.

        1. remove emitters within 2 px of their region fitted with photons below
           prune_fraction x the median of those emitters;
        2. merge emitters of a region fitted closer than merge_distance (and, if merge_dz is
           given, closer than merge_dz nm in z); the brighter one keeps the summed photons;
        3. add an emitter at every peak of the residual (data - model, Gaussian-smoothed
           with `smooth` px and divided by its Poisson noise) above `snr` that is at least
           min_distance from the emitters of the region, while free slots last. Its z and
           photons are those of the current PSF (z every z_step_nm over the fitted z range)
           that best fit the residual around it (least squares).
        """
        from scipy import ndimage
        var = [np.array(v, np.float32).copy() for v in raw_variables]
        w = self.weight
        pos = var[0]*w[2]
        N, K = self.active.shape
        I = var[2].reshape(N, K)*w[0]
        act = self.active.copy()
        R = self.region_size
        zr = pos[act, 0]
        zlo, zhi = np.quantile(zr, 0.005), np.quantile(zr, 0.995)

        near = self.outside_distance(pos) <= 2
        ref = np.median(I[act & near])
        faint = act & near & (I < prune_fraction*ref)
        act &= ~faint

        n_merged = self._merge(act, pos, I, merge_distance, merge_dz)

        # residual peaks, in the region plus search_margin pixels around it
        e = int(self.search_margin or 0)
        if e > 0:
            dat, model = self._residual_ext(var, act, pos, I, e)
            r = dat-model
        else:
            r = np.asarray(rois, np.float32)-np.asarray(model, np.float32)
        valid = np.isfinite(r)
        valid[:, :2] = valid[:, -2:] = False
        valid[:, :, :2] = valid[:, :, -2:] = False
        valid = ndimage.binary_erosion(valid, np.ones((1, 5, 5), bool))  # 2 px from image edges too
        r0 = np.where(np.isfinite(r), r, 0).astype(np.float32)
        rs = ndimage.gaussian_filter(r0, (0, smooth, smooth), mode='constant')
        vs = ndimage.gaussian_filter(np.maximum(np.nan_to_num(model, nan=1.0), 1e-3),
                                     (0, smooth/np.sqrt(2), smooth/np.sqrt(2)), mode='nearest')/(4*np.pi*smooth**2)
        s = np.where(valid, rs/np.sqrt(vs), -np.inf)
        peak = (s == ndimage.maximum_filter(s, size=(1, 5, 5))) & (s > snr)
        nb, py, px = np.nonzero(peak)
        # sub-pixel: centroid of the positive smoothed residual over 3 x 3
        o = np.arange(-1, 2)
        win = np.maximum(s[nb[:, None, None], py[:, None, None]+o[None, :, None], px[:, None, None]+o[None, None, :]], 0)
        tot = np.maximum(win.sum(axis=(1, 2)), 1e-9)
        yy = py+np.einsum('eij,i->e', win, o)/tot-e
        xx = px+np.einsum('eij,j->e', win, o)/tot-e

        new, n_full, n_close = [], 0, 0
        for i in np.argsort(-s[nb, py, px]):
            n = nb[i]
            ks = np.nonzero(act[n])[0]
            if ks.size and np.hypot(pos[n, ks, 1]-yy[i], pos[n, ks, 2]-xx[i]).min() < min_distance:
                n_close += 1
                continue
            free = np.nonzero(~act[n])[0]
            if free.size == 0:
                n_full += 1
                continue
            k = free[0]
            act[n, k] = True
            pos[n, k, 1:] = (yy[i], xx[i])
            self.anchor[n, k] = (yy[i], xx[i]) if self.bound_added else (np.nan, np.nan)
            self.source[n, k] = self.n_updates+1
            new.append((n, k))

        if new:
            nn, kk = np.array(new).T
            pz = self.data.pixelsize_z*1000
            zg = np.arange(zlo, zhi+1e-6, z_step_nm/pz).astype(np.float32)
            P = self.data.patch_size
            h = P//2
            pg = np.zeros((len(zg), 3), np.float32)
            pg[:, 0] = zg
            zeros = torch.zeros(len(zg), dtype=torch.long, device=im.DEVICE)
            psf = im.tonumpy(self._patches(self._pupil(im.totensor(var[3])), im.totensor(pg),
                                           im.totensor(var[4]), im.totensor(var[5]), zeros, 0))
            rp = np.pad(r, ((0, 0), (h, h), (h, h)), constant_values=np.nan)
            ay = np.round(pos[nn, kk, 1]).astype(int)+e
            ax = np.round(pos[nn, kk, 2]).astype(int)+e
            q = np.arange(P)
            crops = rp[nn[:, None, None], ay[:, None, None]+q[None, :, None], ax[:, None, None]+q[None, None, :]]
            m = np.isfinite(crops)
            c = np.where(m, crops, 0)
            num = np.einsum('epq,zpq->ez', c, psf)
            den = np.einsum('epq,zpq->ez', m.astype(np.float32), psf**2)
            amp = num/den
            gain = np.where(amp > 0, num**2/den, -np.inf)
            zi = np.argmax(gain, axis=1)
            pos[nn, kk, 0] = zg[zi]
            I[nn, kk] = np.maximum(amp[np.arange(len(nn)), zi], prune_fraction*ref)

        pos[~act] = (self.zfocus, R/2, R/2)
        I[~act] = ref
        self.anchor = self.anchor.copy()
        self.anchor[~act] = np.nan
        self.source = np.where(act, self.source, -1).astype(np.int8)
        self.n_updates += 1
        self.active = act
        self.data.active = act
        var[0] = (pos/w[2]).astype(np.float32)
        var[2] = (I/w[0]).reshape(N, K, 1, 1).astype(np.float32)
        # region and slot of the emitters removed and added in this update (for diagnostics)
        self.last_update = dict(removed=np.argwhere(faint), added=np.array(new, np.int64).reshape(-1, 2))
        counts = dict(removed=int(faint.sum()), merged=n_merged, added=len(new),
                      peaks_near_emitter=n_close, peaks_no_slot=n_full, emitters=int(act.sum()))
        return var, counts

    # ------------------------------------------------------------------ outliers
    def region_mse(self, forward_images, rois):
        """Normalized squared residual per region, as in Fitter.relearn_smlm."""
        return np.mean(np.square(forward_images-rois), axis=(-2, -1))/np.mean(rois, axis=(-2, -1))

    def drop_regions(self, mask, raw_variables):
        """Keep regions where mask is True; returns the matching raw (scaled) variables."""
        self.data.subset(mask)
        self.active = np.asarray(self.data.active, bool)
        self.origins = np.asarray(self.data.centers, np.float32)
        self.zweight = self.zweight[mask]
        self.anchor = self.anchor[mask]
        self.source = self.source[mask]
        var = list(raw_variables)
        var[0], var[1], var[2] = var[0][mask], var[1][mask], var[2][mask]
        return var
