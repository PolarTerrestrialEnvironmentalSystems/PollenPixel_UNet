# Optional example: replay the sequential production result at 5 ka

`data/` contains the unadjusted D Gaussian128 reference map, final ice/water export,
water mask, Natural Earth land-domain mask and label-assisted ice mask. These are
**sequential production references**, not the output of the independent
[5 ka snapshot](../snapshot_5ka/README.md). Corrected 5 ka votes live with that snapshot.

## Reproduce the final export locally

From the repository root:

```bash
python tools/postprocess_5ka.py --output runs/5ka-export-new/landcover_LCov5000_final.tif
```

This uses only included files and compares every output pixel to the saved final
map. The original check matched all 149,040,000 pixels. It does not train a model.

## Replay the original trained model

Exact sequential 5 ka replay needs its original completed runtime and D 4.5 ka
weights/map/confidence, unlike a fresh snapshot. On a machine with those sources:

```bash
python tools/single_age.py export --runtime /path/to/chains/D_swept_onehot/5000 --destination /data/unet-5ka
python tools/single_age.py verify --package /data/unet-5ka
python tools/single_age.py infer --package /data/unet-5ka --output runs/5ka-inference --device cuda
python tools/single_age.py compare --actual runs/5ka-inference/inference/landcover_LCov5000_predicted.tif --expected examples/sequential_5ka_replay/data/landcover_LCov5000_raw.tif
```

To retrain that age from the original D 4.5 ka weights:

```bash
python tools/single_age.py train --package /data/unet-5ka --output runs/5ka-training --device cuda
```

Those trained checkpoints and predecessor confidence still need transfer; see
[the checklist](../../docs/remaining_transfers.md). Starting a new complete chain
at 1 ka instead generates all its own predecessors.
