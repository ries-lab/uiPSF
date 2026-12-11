"""Multi-emitter in-situ learning on the real movie (same optics settings as the single-emitter runs).

    python run_insitu_multi.py DATADIR OUTDIR SEEDS.csv ZERNIKE.json [key=value ...]
key=value: multi_emitter options, e.g. add_rounds=2 max_shift=2 max_shift_added=false;
param.<key>=value sets any other parameter, e.g. param.gain=0.46 param.pixel_size.x=0.123
param.keyword=Nup96 param.insitu.frame_range=[1000,11000]. Without param.* overrides the
camera, keyword and frames are those of the first real dataset (gain 0.7471, keyword depth).
Recommended multi_emitter settings: margin_photons=seed add_rounds=2 max_shift=2
max_shift_added=false final_merge=true prune_merge_dz=200
"""
import sys, time, yaml
from pathlib import Path
from omegaconf import OmegaConf
import matplotlib; matplotlib.use('Agg')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from psflearning.psflearninglib import psflearninglib
from psflearning import io

over = [a for a in sys.argv[1:] if '=' in a]
args = [a for a in sys.argv[1:] if '=' not in a]
L = psflearninglib()
L.param = io.param.combine(basefile='config_base', psftype='insitu_multi', channeltype='1ch', sysfile='DM_Li')
L.param.datapath = args[0]
L.param.savename = args[1] + '/psfmodel'
L.param.keyword = 'depth'
L.param.gain = 0.7471
L.param.ccd_offset = 100
L.param.option.insitu.stage_pos = 1
L.param.option.insitu.zernike_index = [5]
L.param.option.insitu.zernike_coeff = [1]
L.param.option.model.const_pupilmag = True
L.param.option.insitu.var_stagepos = False
L.param.plotall = False
L.param.multi_emitter.seed_file = args[2]
L.param.multi_emitter.zernike_file = args[3]
L.param.multi_emitter.zernike_osa_modes = [3, 5, 6, 7, 8, 9]
for a in over:
    k, v = a.split('=', 1)
    if k.startswith('param.'):
        OmegaConf.update(L.param, k[6:], yaml.safe_load(v))
        print(f'{k[6:]} = {OmegaConf.select(L.param, k[6:])!r}')
    else:
        L.param.multi_emitter[k] = yaml.safe_load(v)
        print(f'multi_emitter.{k} = {L.param.multi_emitter[k]!r}')
t0 = time.time()
images = L.load_data()
L.getpsfclass()
dataobj = L.prep_data(images)
resfile = L.iterlearn_psf(dataobj, time=0)
print('result:', resfile, 'wall time %.0f s' % (time.time() - t0))
