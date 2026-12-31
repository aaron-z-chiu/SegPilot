# Data/preprocessing audit, 2026-11-04

This is a pipeline audit, not the final project report. `Report/` is excluded.

## Verified correctness

All **3,680 official trainval pairs** passed: matching native image/mask dimensions; raw labels restricted to 1,2,3; independent reconstruction of bilinear RGB and nearest-neighbor trimap resizing exactly matched the dataset tensors; integer mask mapping was exact; float32 normalization inverted to RGB within 2e-7. No official-test files were accessed in this continuation audit. Existing manifest checks enforce 2,944 training / 736 validation samples, 294 labeled images for the 10% budget, and train-only unlabeled membership.

Forced flip and no-flip checks on all six fixed validation samples exactly matched expected image/mask geometry. With photometric operations replaced by identity, unlabeled weak/strong outputs also exactly matched that geometry and contained no mask. Actual weak/strong differences use only ColorJitter. Annotation-access guard tests independently reject attempts to open unlabeled trimaps.

The numeric mapping is unchanged everywhere: original 1 -> foreground 0; 2 -> background 1; 3 (Oxford's "not classified") -> boundary/uncertain 2. All three are supervised and included in class metrics. The foreground-contour Boundary F1 is a separate geometric metric with Euclidean tolerance 2 pixels; the uncertain band is not treated as a precise contour.

The legacy `CLASSES` tuple and historical plot legend abbreviate the third class as "boundary". This is the name of trimap index 2, not a claim that its pixels are precise contours. New diagnostic labels explicitly say "boundary / uncertain"; the numeric task definition is unchanged.

Rendered and visually inspected six rows of diagnostics: original RGB, native raw trimap, nearest-neighbor resized annotation, annotation overlay, original epoch-20 model prediction, and prediction overlay. Native sizes/aspect ratios, sample IDs and per-image metrics are recorded in the JSON. The original and resized annotations follow the same animal in all six examples. The low-mIoU cat failures do not appear to result from ID mismatch, a swapped class mapping, or a spatial transform mismatch. Substantial foreground areas are absent from those predictions; more favorable dog/cat examples also have imperfect uncertain bands.

## Defects and uncertainty

No preprocessing defect was found, so no data/model change or invalidation of the original baseline is justified. The old evaluation logger lacked validation loss and per-epoch memory/compute telemetry; these are instrumentation gaps, now added without changing the objective, masks, architecture, or selection metric. A regression test checks the validation objective and image-weighted batch aggregation.

Square resizing distorts native aspect ratios and can remove thin detail. The audit establishes correspondence, not the correctness of every human annotation or the adequacy of 256 x 256 resolution. It does not establish that the original model was converged. No reannotation or architectural intervention was performed.

## Evidence

- Machine-readable checks and fixed sample metrics: `figures/continuation_20261104/data-audit/audit.json`.
- Six named PNG and SVG diagnostics in the same directory.
- Audit implementation: `scripts/audit_continuation_data.py`.
- Original artifact inventory: `experiments/continuation_20261104/original-artifact-inventory.json`.
- Automated tests before full training: 16 unit tests passed prior to launching the 60-epoch runs (expanded to 20 unit tests in `tests/`).
