# Final map export processing

This workflow creates presentation/export copies after sequential reconstruction.
It preserves original prescribed ice, adds corrected-label ice, assigns freshwater
210 within the Natural Earth land domain, and keeps ocean as nodata 255. Ice has
precedence. Raw modelled vegetation otherwise remains unchanged.

The original implementation, sealed-plan writer and completed-D-batch record are
preserved in [`engine/`](engine/README.md), especially
[`engine/D_BATCH.md`](engine/D_BATCH.md). Historical absolute defaults describe
the original workspace; pass explicit paths when using another checkout.

These maps are not sequential feedback, and imposed ice/water categories are not
model probabilities or independent validation predictions. Preserve the original
confidence files and spatial-fold scores.

A small, completely local replay of the completed 5 ka export is documented in
[the sequential-age example](../../examples/sequential_5ka_replay/README.md).
