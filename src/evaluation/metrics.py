import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def foreground_contour(mask):
    foreground = mask == 0
    return foreground & ~binary_erosion(foreground, structure=np.ones((3, 3)), border_value=1)


def boundary_counts(prediction, target, tolerance=2):
    pred, truth = foreground_contour(prediction), foreground_contour(target)
    p, t = int(pred.sum()), int(truth.sum())
    matched_p = int((pred & (distance_transform_edt(~truth) <= tolerance)).sum()) if t else 0
    matched_t = int((truth & (distance_transform_edt(~pred) <= tolerance)).sum()) if p else 0
    return np.array([matched_p, p, matched_t, t], dtype=np.int64)


class SegmentationMetrics:
    def __init__(self, classes=3, tolerance=2):
        self.matrix = np.zeros((classes, classes), dtype=np.int64)
        self.boundaries = np.zeros(4, dtype=np.int64)
        self.classes, self.tolerance = classes, tolerance

    def update(self, prediction, target):
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target shapes differ")
        if prediction.min() < 0 or prediction.max() >= self.classes or target.min() < 0 or target.max() >= self.classes:
            raise ValueError("Invalid class indices")
        self.matrix += np.bincount((target*self.classes+prediction).ravel(), minlength=self.classes**2).reshape(self.classes, self.classes)
        if prediction.ndim == 2:
            prediction, target = prediction[None], target[None]
        for pred, truth in zip(prediction, target):
            self.boundaries += boundary_counts(pred, truth, self.tolerance)

    def compute(self):
        tp = np.diag(self.matrix).astype(float)
        total = self.matrix.sum(0) + self.matrix.sum(1)
        union = total - tp
        iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
        dice = np.divide(2*tp, total, out=np.full_like(tp, np.nan), where=total > 0)
        mp, p, mt, t = self.boundaries
        precision, recall = (mp/p if p else 0.0), (mt/t if t else 0.0)
        bf1 = 2*precision*recall/(precision+recall) if precision+recall else float(p == 0 and t == 0)
        return {"miou": float(np.nanmean(iou)), "dice": float(np.nanmean(dice)),
                "per_class_iou": [float(x) if np.isfinite(x) else None for x in iou],
                "per_class_dice": [float(x) if np.isfinite(x) else None for x in dice],
                "boundary_f1": float(bf1), "boundary_precision": float(precision),
                "boundary_recall": float(recall), "boundary_counts": self.boundaries.tolist(),
                "confusion_matrix": self.matrix.tolist(), "pixels": int(self.matrix.sum()),
                "boundary_tolerance_pixels": self.tolerance}
