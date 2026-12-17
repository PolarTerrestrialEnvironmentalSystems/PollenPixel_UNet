# Files to collect when the production run is accessible

For the 5 ka production D run, retain the original completed runtime rather
than assembling a new cold-fit plan. The map source is recorded in
`provenance/5ka_reference.json`; its production directory is:

```text
/albedo/work/projects/p_landcoverUNET/unet/runs/something_old_new_sequential_BD_20261210_190023/chains/D_swept_onehot/5000
```

On a machine with that run and its registered inputs mounted, run the exporter
from this repository:

```bash
python tools/single_age.py export \
  --runtime /albedo/work/projects/p_landcoverUNET/unet/runs/something_old_new_sequential_BD_20261210_190023/chains/D_swept_onehot/5000 \
  --destination /your/archive/location/unet-5ka
```

The exporter follows the saved input and warm-checkpoint receipts, including the
exact 4.5 ka confidence and checkpoint. It does not need to train earlier ages.
It also copies the 5 ka final weights for inference-only replay. A partial export
is retained on failure and must not be used as a completed package.

If the run has been relocated, restore its registered paths or collect the
original plan and receipts before adapting the relocation. Do not edit the
scientific settings, replace predecessors with unrelated experiments, or use
postprocessed maps as feedback.

Already available here: corrected 5 ka labels/class CSV, raw/final reference
maps, water and final export masks. The 12-band predictor, original modern map,
historical normalization and distance CSV are present in the parent workspace;
their local locations are recorded in `provenance/local_input_inventory.json`.
The full-grid predictor remains outside Git.
