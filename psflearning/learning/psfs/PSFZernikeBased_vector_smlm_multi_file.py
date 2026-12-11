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
        I0[~self.active] = np.median(I0[self.active])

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

    def _place(self, patches, target, yx, ncanvas):
        """Add patches (E, P, P) into ncanvas region images at the pixel nearest to yx
        (E, 2, region pixels); target (E,) selects the canvas. Returns (ncanvas, R, R)."""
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
        return canvas.reshape(ncanvas, C, C)[:, m:m+R, m:m+R]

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
        var = list(raw_variables)
        var[0], var[1], var[2] = var[0][mask], var[1][mask], var[2][mask]
        return var
