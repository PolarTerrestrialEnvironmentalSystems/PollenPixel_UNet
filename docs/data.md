# Single-age data package

For a **fresh standalone snapshot**, use [snapshot.md](snapshot.md). It requires
the included 5 ka labels/mask and five shared inputs, with no predecessor weights,
map or confidence. The table below applies to exact sequential production replay.

The full-grid 5 ka package needs:

| Input | Reason |
|---|---|
| Corrected `LCov_5000/vote_counts_new.tif` and `band_classes_new.csv` | Raw observer votes, mask and class order |
| `all_ENVI_ALA_masked.tif` | Twelve registered predictor bands; about 3.4 GB |
| Original `ALA_reclass.tif`, `water_mask.tif` | Modern categorical input and water |
| Actual cached dynamic ice, its manifest and effective union | Exact 5 ka ice prescription |
| Frozen plan, normalization and distance CSV | Statistics, windows, schema and configuration |
| D 4500 final checkpoint, Gaussian128 prediction and confidence | Sequential initialization and feedback |
| D 5000 final checkpoint | Replay inference without training |
| Completion and provenance receipts | Bind weights/maps/data to the same production run |

The existing local 5 ka historical snapshot checkpoint belongs to a different
experiment. A production D map without matching confidence/weights is insufficient.
For fold replay, export the fold-specific inputs and weights instead; the new
single-age tool deliberately accepts production `D_swept_onehot` only.

`tools/single_age.py export` verifies the frozen runtime plan, engine manifest,
input receipts and final-checkpoint receipt, copies inputs with no transformation,
and writes relative references plus SHA-256 and byte counts. The destination
must be new and outside the source runtime. Verification uses only Python's
standard library. Retain the completed package directory on a data archive;
its `package.json` is the index. The tool does not upload data or assign a DOI.
Review raw data redistribution rights before publishing the archive.

The 26 MB corrected 5 ka vote raster and its class CSV are included in
`examples/5ka/observer_labels/LCov_5000/`. Derived export masks and the exact
water source are also included, enabling a complete final-map export replay.
`provenance/local_input_inventory.json` describes the source files found during
assembly. It is an availability inventory, not a seal of the eventual full
reproduction package.
