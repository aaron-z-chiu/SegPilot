# Development protocol (not the final project report)

**Historical initial-stage protocol:** The completed fifteen-run study follows the subsequent CONTINUATION_PROTOCOL.md and timestamped RESEARCH_LOG.md amendments. Final frozen test results are in results/final/summary.json; the completed research paper is Report/main.tex. Earlier stage/pending statements below describe the original development phase.

## Research question and planned comparisons

Can confidence-aware pseudo-labeling improve label efficiency in three-class pet segmentation? Compare supervised U-Net, naive teacher pseudo-labeling, confidence thresholding, confidence weighting, and an optional boundary extension. These are experimental configurations; improvement and novelty are not established.

Stage 1 establishes one from-scratch supervised baseline. The initial run uses 10% labels, seed 42, 256 x 256 input, 20 maximum epochs, batch size 8, a compact U-Net, AdamW, and validation-based checkpoint selection. This is a development result, not a repeated-seed core comparison. No test feedback will change this run's hyperparameters.

## Data isolation

Use Oxford's official trainval and test lists. Hold out 20% of trainval with breed-stratified splitting, split seed 2026. The remaining images form the training pool. A separately seeded permutation (label seed 42) defines nested prefixes of floor(0.05 N), floor(0.10 N), and floor(0.20 N) labels. Model seeds do not change the validation or labeled subsets, enabling controlled seed comparisons. If label-selection uncertainty is studied later, vary label seed explicitly.

Original PNG values are 1=pet/foreground, 2=background, 3=not classified (the bundled Oxford annotation README's wording). Following the project specification, model the third trimap region as a boundary/uncertain class; it is not a precise geometric contour. Subtract one to obtain model indices 0,1,2. Boundary/uncertain is a supervised class, not an ignored label. Resize masks with nearest-neighbor interpolation and RGB images with bilinear interpolation. Evaluate all images at 256 x 256 consistently. The labeled fraction counts images, not pixels.

Unlabeled samples must use a separate image-only dataset. It must never open a trimap or return a target. Dataset preparation may audit the public archive's masks for format integrity; this does not supply targets to semi-supervised optimization. Validation and test datasets must not enter either training loader. Test is accessed only for explicit final evaluation after validation-based checkpoint selection.

## Model and losses

A compact U-Net follows Ronneberger et al. with configurable channel width/depth, skip connections, group normalization, bilinear upsampling, and no pretrained weights. This practical adaptation is not a reproduction of the original architecture. Supervised loss is pixelwise mean cross entropy plus 0.5 times macro soft Dice loss with smoothing 1e-6. Dice is calculated across batch/spatial dimensions per class, then averaged. AdamW and cosine learning-rate decay use the same schedule in controlled comparisons. Early stopping uses validation mIoU only.

Planned teacher-student methods follow the EMA idea of Mean Teacher and the weak/strong confidence selection idea of FixMatch, adapted to dense predictions. Shared geometric transformations must precede weak/strong photometric views. Let c_i=max softmax(teacher(x_weak)) and y_i=argmax. Naive weight w_i=1; threshold w_i=1[c_i >= tau]; confidence weight w_i=1[c_i >= tau] c_i^gamma. Define L_u = sum_i w_i CE(student(x_strong)_i,y_i) / number_of_pixels. Using all-pixel normalization makes low coverage reduce the unsupervised contribution and avoids division by zero. Total loss is L_s + lambda(t) L_u. EMA updates teacher parameters after student steps; the teacher stays in evaluation mode with gradients disabled. Track mean confidence, selected fraction, and effective weight separately. Boundary strategies remain an ablation, with no assumed benefit.

Stage 2 implements these three reusable pseudo-label variants. The supplied full-run confidence configuration uses EMA decay 0.99, tau=0.8, gamma=2, one labeled-only warmup epoch, and a five-epoch linear ramp of lambda to 1. These initial settings are not optimized or supported as improvements. The teacher also updates during warmup. Each labeled update consumes at most one same-sized unlabeled batch; the unlabeled pool is reshuffled per epoch and only the consumed prefix contributes that epoch. Record consumed image counts. The student is validated and evaluated consistently across all methods; the teacher is used for pseudo-label generation, not a separately selected test predictor. Only photometric weak/strong differences are used after one shared horizontal flip. Full research runs and stronger augmentation/threshold ablations remain future work.

## Metrics

Accumulate a 3 x 3 confusion matrix over the entire evaluation split. Compute per-class IoU=TP/(TP+FP+FN), Dice=2TP/(2TP+FP+FN), and macro means. Exclude classes absent in both prediction and ground truth from the macro mean and record their value as null. Values are fractions, not percentages.

Boundary F1 uses the contour of the foreground class (index 0), rather than interpreting the entire uncertain trimap band as a contour. A contour is the foreground minus its 3 x 3 binary erosion (outside-image value 1, so the image frame is not artificially counted). A predicted contour pixel matches if an annotated contour pixel is within Euclidean distance 2 at evaluation resolution, and conversely for recall. Pool matched/predicted/ground-truth contour counts across the split and take the harmonic mean of precision and recall. All-empty boundaries yield 1; one-sided empty boundaries yield 0. This explicitly chosen tolerance protocol is not claimed to equal a benchmark implementation.

Log wall-clock training time, epoch time, parameter count, and peak PyTorch allocated/reserved CUDA memory. These memory figures exclude display use and allocations outside PyTorch. Record validation/test inference times separately. Save configs, exact dependency versions, split file hashes, model/optimizer/scheduler/scaler states, random states, and loader generator states. Resume at epoch boundaries; interrupted partial epochs are replayed.

## Later research grid

Use label budgets 5%,10%,20% and training seeds 42,43,44 for the core comparisons after pipeline validation. Keep split/label seeds, model, optimizer, maximum epochs, labeled batches per epoch, and augmentation constant. Semi-supervised methods do additional computation; record it. Select thresholds and weighting settings on validation only; lock choices before accessing test. Report every seed and mean/sample standard deviation, including negative results. Incomplete runs must never appear as completed results. Do not start the full grid during initial setup.

## Sources

- [Oxford-IIIT Pet dataset and license](https://www.robots.ox.ac.uk/~vgg/data/pets/), Parkhi et al., CVPR 2012.
- [Torchvision dataset implementation](https://docs.pytorch.org/vision/stable/_modules/torchvision/datasets/oxford_iiit_pet.html) for official archive URLs/checksums.
- [fast.ai dataset URL](https://github.com/fastai/fastai/blob/master/fastai/data/external.py) and [published mirror checks](https://github.com/fastai/fastai/blob/master/fastai/data/download_checks.py). Oxford's host was unreachable during initial execution; the published fast.ai redistribution is a documented source deviation, with the original official trainval/test protocol retained.
- [U-Net](https://arxiv.org/abs/1505.04597), Ronneberger et al., 2015.
- [Mean Teacher](https://arxiv.org/abs/1703.01780), Tarvainen and Valpola, 2017.
- [FixMatch](https://arxiv.org/abs/2001.07685), Sohn et al., 2020.
- [Official PyTorch installation guidance](https://pytorch.org/get-started/locally/) and [version-specific CUDA wheels](https://pytorch.org/get-started/previous-versions/), checked 2026-11-04. The start-page selector contained an older version label; version-specific guidance and the actual stable wheel index resolved the installation choice.
