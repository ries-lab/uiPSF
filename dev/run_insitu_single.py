"""Single-emitter in-situ learning on a real movie (as demo/demo_insituPSF_1ch.ipynb).

    python run_insitu_single.py DATADIR OUTDIR [param.key=value ...]
e.g. param.gain=0.46 param.pixel_size.x=0.123 param.keyword=Pos1_Nup96 param.insitu.frame_range=[1000,11000]
"""
import sys, time, yaml
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
from omegaconf import OmegaConf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from psflearning.psflearninglib import psflearninglib
from psflearning import io

over = [a for a in sys.argv[1:] if '=' in a]
args = [a for a in sys.argv[1:] if '=' not in a]
L = psflearninglib()
L.param = io.param.combine(basefile='config_base', psftype='insitu', channeltype='1ch', sysfile='DM_Li')
L.param.datapath = args[0]
L.param.savename = args[1] + '/psfmodel_iter'
L.param.keyword = 'depth'
L.param.gain = 0.7471
L.param.ccd_offset = 100
L.param.roi.peak_height = 0.3
L.param.option.insitu.stage_pos = 1
L.param.option.insitu.zernike_index = [5]
L.param.option.insitu.zernike_coeff = [1]
L.param.option.model.const_pupilmag = True
L.param.option.insitu.var_stagepos = False
L.param.plotall = False
for a in over:
    k, v = a.split('=', 1)
    k = k[6:] if k.startswith('param.') else k
    OmegaConf.update(L.param, k, yaml.safe_load(v))
    print(f'{k} = {OmegaConf.select(L.param, k)!r}')
t0 = time.time()
images = L.load_data()
L.getpsfclass()
dataobj = L.prep_data(images)
resfile = L.iterlearn_psf(dataobj, time=0)
print('result:', resfile, 'wall time %.0f s' % (time.time() - t0))
