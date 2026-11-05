"""Post-training confidence diagnostics; never used by the optimization loop."""
import numpy as np
from scipy.ndimage import distance_transform_edt

from src.evaluation.metrics import foreground_contour


class PredictionDiagnostics:
    def __init__(self, threshold=0.8, select_all=False, bins=10):
        self.threshold, self.select_all, self.bins = threshold, select_all, bins
        self.matrix = np.zeros((3,3), dtype=np.int64)
        self.selected_matrix = np.zeros((3,3), dtype=np.int64)
        self.bin_count = np.zeros(bins, dtype=np.int64)
        self.bin_confidence = np.zeros(bins, dtype=float)
        self.bin_correct = np.zeros(bins, dtype=np.int64)
        self.regions = {name: np.zeros(4, dtype=np.int64) for name in
                        ("uncertain_class", "near_foreground_contour_2px", "far_from_foreground_contour")}

    def update(self, confidence, prediction, target):
        confidence, prediction, target = map(np.asarray, (confidence, prediction, target))
        if confidence.shape != prediction.shape or prediction.shape != target.shape:
            raise ValueError("Diagnostic shapes differ")
        if not np.isfinite(confidence).all() or confidence.min() < 0 or confidence.max() > 1:
            raise ValueError("Invalid confidence")
        if not np.isin(prediction, [0,1,2]).all() or not np.isin(target, [0,1,2]).all():
            raise ValueError("Invalid classes")
        selected = np.ones_like(prediction, dtype=bool) if self.select_all else confidence >= self.threshold
        correct = prediction == target
        encoded = (target*3 + prediction).ravel()
        self.matrix += np.bincount(encoded, minlength=9).reshape(3,3)
        self.selected_matrix += np.bincount(encoded[selected.ravel()], minlength=9).reshape(3,3)
        indices = np.minimum((confidence.ravel()*self.bins).astype(int), self.bins-1)
        self.bin_count += np.bincount(indices, minlength=self.bins)
        self.bin_confidence += np.bincount(indices, weights=confidence.ravel(), minlength=self.bins)
        self.bin_correct += np.bincount(indices, weights=correct.ravel(), minlength=self.bins).astype(np.int64)
        if target.ndim == 2:
            target, selected, correct = target[None], selected[None], correct[None]
        for truth, selection, accuracy in zip(target, selected, correct):
            contour = foreground_contour(truth)
            near = distance_transform_edt(~contour) <= 2 if contour.any() else np.zeros_like(truth, dtype=bool)
            for name, region in (("uncertain_class", truth == 2), ("near_foreground_contour_2px", near),
                                 ("far_from_foreground_contour", ~near)):
                self.regions[name] += [int(region.sum()), int((region & ~accuracy).sum()),
                                      int((region & selection).sum()), int((region & selection & accuracy).sum())]

    def compute(self):
        total, selected = int(self.matrix.sum()), int(self.selected_matrix.sum())
        if not total:
            raise ValueError("No diagnostic pixels")
        bins, ece = [], 0.0
        for index, count in enumerate(self.bin_count):
            confidence = float(self.bin_confidence[index]/count) if count else None
            accuracy = float(self.bin_correct[index]/count) if count else None
            if count:
                ece += count/total * abs(confidence-accuracy)
            bins.append({"lower": index/self.bins, "upper": (index+1)/self.bins, "count": int(count),
                         "mean_confidence": confidence, "accuracy": accuracy})
        classes = []
        for index, name in enumerate(("foreground","background","boundary_uncertain")):
            pred, chosen = int(self.matrix[:,index].sum()), int(self.selected_matrix[:,index].sum())
            truth = int(self.matrix[index,:].sum())
            classes.append({"class": name, "predicted_pixels": pred, "selected_predicted_pixels": chosen,
                            "coverage_of_predicted_class": chosen/pred if pred else None,
                            "selected_accuracy_of_predicted_class": float(self.selected_matrix[index,index]/chosen) if chosen else None,
                            "truth_pixels": truth, "selected_fraction_of_truth_class": float(self.selected_matrix[index,:].sum()/truth) if truth else None})
        regions = {}
        for name, (pixels, errors, chosen, correct) in self.regions.items():
            regions[name] = {"pixels": int(pixels), "errors": int(errors), "error_rate": float(errors/pixels) if pixels else None,
                             "selected_coverage": float(chosen/pixels) if pixels else None,
                             "selected_accuracy": float(correct/chosen) if chosen else None}
        return {"pixels": total, "selected_pixels": selected, "selected_coverage": selected/total,
                "all_pixel_accuracy": float(np.trace(self.matrix)/total),
                "selected_pixel_accuracy": float(np.trace(self.selected_matrix)/selected) if selected else None,
                "mean_confidence": float(self.bin_confidence.sum()/total), "ece_10_bins": float(ece),
                "confusion_matrix": self.matrix.tolist(), "selected_confusion_matrix": self.selected_matrix.tolist(),
                "classes": classes, "confidence_bins": bins, "regions": regions}
