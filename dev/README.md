# dev scripts: multi-emitter in-situ learning

Run from any directory with the dnn-smlm environment. Seeds and Zernike start values come from
dnn_smlm_init (`dev/run_real.py`, `localizations.csv`, `zernike.json`).

| script | purpose |
|---|---|
| `run_insitu_multi.py DATADIR OUTDIR SEEDS.csv ZERNIKE.json [key=value ...]` | multi-emitter learning (insitu_zernike_multi); `key=value` sets multi_emitter options, `param.<key>=value` any other parameter |
| `run_insitu_single.py DATADIR OUTDIR [param.<key>=value ...]` | single-emitter in-situ learning, for comparison |
| `make_figures.py RESULT.h5 OUTDIR NAME` | learned_param.png and psf_vs_data.png |
| `compare_real.py OUT.png A.h5:label B.h5:label ...` | Zernike / I_model differences between results |
| `trace_add.py DATADIR OUTDIR SEEDS.csv ZERNIKE.json [key=value ...]` | runs run_insitu_multi.py and saves positions after each fit and emitter update (trace.npz) |
| `added_examples.py OUTDIR trace.npz OUT.png ...` | example regions: data, residuals before/after add rounds, seeds and added emitters |

Recommended multi_emitter settings:
`margin_photons=seed add_rounds=2 max_shift=2 max_shift_added=false final_merge=true prune_merge_dz=200`

Example (Nup96, ORCA camera):
```
python dev/run_insitu_multi.py ~/Documents/data/ out SEEDS.csv ZERNIKE.json \
  add_rounds=2 max_shift=2 max_shift_added=false \
  param.gain=0.46 param.pixel_size.x=0.123 param.pixel_size.y=0.123 \
  param.keyword=Pos1_Nup96 "param.insitu.frame_range=[1000,11000]"
```
