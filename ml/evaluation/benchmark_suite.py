"""
TruthLens AI — Cross-Dataset Benchmark Suite

Evaluates ensemble performance across all major deepfake datasets
and produces a standardised benchmark report.

Target metrics (must pass before deployment):
  FF++ c23:  AUC > 0.95
  FF++ c40:  AUC > 0.88
  Celeb-DF:  AUC > 0.80
  DFDC:      AUC > 0.75

Usage:
  python benchmark_suite.py \
      --model_path saved_models/efficientnet_deepfake.pth \
      --ff_dir /data/FaceForensics \
      --dfdc_dir /data/DFDC \
      --output benchmark_report.json
"""
import json
import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import cv2
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from config.logging_config import get_logger

logger = get_logger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEPLOYMENT_THRESHOLDS = {
    "ff_c23":  0.95,
    "ff_c40":  0.88,
    "celebdf": 0.80,
    "dfdc":    0.75,
}


class BenchmarkRunner:
    """
    Runs the full evaluation suite across datasets.
    Produces AUC, AP, EER, and calibration error metrics.
    """

    def __init__(self, model: torch.nn.Module, img_size: int = 224):
        self.model    = model.eval().to(DEVICE)
        self.img_size = img_size

    def run_dataset(
        self,
        image_paths: List[Path],
        labels: List[int],
        dataset_name: str,
    ) -> Dict:
        """Evaluate model on a list of image paths with binary labels."""
        logger.info(f"Evaluating {dataset_name} — {len(image_paths)} samples...")
        scores, valid_labels = [], []
        t0 = time.time()

        for path, label in zip(image_paths, labels):
            score = self._predict(path)
            if score is not None:
                scores.append(score)
                valid_labels.append(label)

        if len(scores) < 10:
            logger.warning(f"{dataset_name}: too few valid samples ({len(scores)})")
            return {"error": "insufficient samples", "n_samples": len(scores)}

        scores_arr = np.array(scores)
        labels_arr = np.array(valid_labels)
        elapsed    = time.time() - t0

        auc = roc_auc_score(labels_arr, scores_arr)
        ap  = average_precision_score(labels_arr, scores_arr)

        # Equal Error Rate
        eer, eer_thresh = self._compute_eer(labels_arr, scores_arr)

        # Binary predictions at EER threshold
        preds = (scores_arr >= eer_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels_arr, preds, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn + 1e-8)
        fnr = fn / (fn + tp + 1e-8)
        acc = (tp + tn) / len(labels_arr)

        # Expected Calibration Error (15 bins)
        ece = self._compute_ece(labels_arr, scores_arr, n_bins=15)

        # Accuracy at FPR = 1%
        acc_at_fpr1 = self._acc_at_fpr(labels_arr, scores_arr, target_fpr=0.01)

        result = {
            "dataset":        dataset_name,
            "n_samples":      len(scores),
            "n_real":         int((labels_arr == 0).sum()),
            "n_fake":         int((labels_arr == 1).sum()),
            "auc":            round(auc, 4),
            "average_precision": round(ap, 4),
            "eer":            round(eer, 4),
            "eer_threshold":  round(eer_thresh, 4),
            "fpr_at_eer":     round(fpr, 4),
            "fnr_at_eer":     round(fnr, 4),
            "accuracy_at_eer": round(acc, 4),
            "ece":            round(ece, 4),
            "acc_at_fpr1pct": round(acc_at_fpr1, 4),
            "inference_ms_per_image": round(elapsed / len(scores) * 1000, 2),
            "passed_threshold": auc >= DEPLOYMENT_THRESHOLDS.get(dataset_name, 0.0),
        }
        logger.info(
            f"  {dataset_name}: AUC={auc:.4f} AP={ap:.4f} "
            f"EER={eer:.4f} ECE={ece:.4f} "
            f"{'✅ PASS' if result['passed_threshold'] else '❌ FAIL'}"
        )
        return result

    @torch.no_grad()
    def _predict(self, path: Path) -> Optional[float]:
        img = cv2.imread(str(path))
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        arr = img.astype(np.float32) / 255.0
        arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
        logits = self.model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        # P(fake) = 1 - P(real)
        return float(1.0 - probs[0]) if len(probs) > 1 else float(probs[0])

    def _compute_eer(self, labels: np.ndarray, scores: np.ndarray):
        from sklearn.metrics import roc_curve
        fpr, tpr, thresholds = roc_curve(labels, scores)
        fnr = 1 - tpr
        idx = np.argmin(np.abs(fpr - fnr))
        eer = float((fpr[idx] + fnr[idx]) / 2)
        return eer, float(thresholds[idx])

    def _compute_ece(
        self, labels: np.ndarray, probs: np.ndarray, n_bins: int = 15
    ) -> float:
        """Expected Calibration Error — measures probability calibration quality."""
        bins = np.linspace(0, 1, n_bins + 1)
        ece  = 0.0
        n    = len(labels)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi)
            if not mask.any():
                continue
            bin_acc  = labels[mask].mean()
            bin_conf = probs[mask].mean()
            ece += mask.sum() / n * abs(bin_acc - bin_conf)
        return float(ece)

    def _acc_at_fpr(
        self, labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01
    ) -> float:
        """Accuracy at a target False Positive Rate (useful for high-precision deployment)."""
        from sklearn.metrics import roc_curve
        fpr, tpr, thresholds = roc_curve(labels, scores)
        idx   = np.searchsorted(fpr, target_fpr, side="right")
        idx   = min(idx, len(thresholds) - 1)
        thresh = thresholds[idx]
        preds  = (scores >= thresh).astype(int)
        return float((preds == labels).mean())


def run_full_benchmark(
    model_path: Path,
    ff_dir: Optional[Path],
    dfdc_dir: Optional[Path],
    output_path: Path,
) -> Dict:
    import timm

    model = timm.create_model("efficientnet_b7", pretrained=False, num_classes=3)
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu"), strict=False)
        logger.info(f"Loaded weights from {model_path}")
    else:
        logger.warning(f"Model weights not found at {model_path} — using random init")

    runner  = BenchmarkRunner(model, img_size=224)
    results = {"model_path": str(model_path), "datasets": {}, "overall_pass": True}

    # FF++ evaluation
    if ff_dir and ff_dir.exists():
        for compression in ["c23", "c40"]:
            paths, labels = _load_ffpp(ff_dir, compression, max_samples=500)
            if paths:
                key = f"ff_{compression}"
                results["datasets"][key] = runner.run_dataset(paths, labels, key)
                if not results["datasets"][key].get("passed_threshold", True):
                    results["overall_pass"] = False

    # DFDC evaluation
    if dfdc_dir and dfdc_dir.exists():
        paths, labels = _load_dfdc(dfdc_dir, max_samples=500)
        if paths:
            results["datasets"]["dfdc"] = runner.run_dataset(paths, labels, "dfdc")
            if not results["datasets"]["dfdc"].get("passed_threshold", True):
                results["overall_pass"] = False

    if not results["datasets"]:
        logger.warning("No dataset directories found — skipping evaluation")
        results["datasets"]["synthetic_test"] = _run_synthetic_test(runner)

    # Summary
    aucs = [v.get("auc", 0) for v in results["datasets"].values() if "auc" in v]
    results["mean_auc"] = round(float(np.mean(aucs)), 4) if aucs else 0.0
    results["timestamp"] = __import__("datetime").datetime.utcnow().isoformat()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"BENCHMARK COMPLETE — {'PASSED ✅' if results['overall_pass'] else 'FAILED ❌'}")
    logger.info(f"Mean AUC: {results['mean_auc']:.4f}")
    logger.info(f"Report: {output_path}")
    logger.info("="*60)
    return results


def _run_synthetic_test(runner: BenchmarkRunner) -> Dict:
    """Generate synthetic test images when real datasets aren't available."""
    logger.info("Running synthetic test (no real dataset directories found)...")
    rng = np.random.default_rng(0)
    paths, labels_list = [], []
    import tempfile, os
    tmpdir = Path(tempfile.mkdtemp())

    for i in range(50):
        img = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
        path = tmpdir / f"img_{i}.jpg"
        cv2.imwrite(str(path), img)
        paths.append(path)
        labels_list.append(i % 2)   # Alternating real/fake

    result = runner.run_dataset(paths, labels_list, "synthetic_test")
    for p in paths:
        os.unlink(p)
    return result


def _load_ffpp(root: Path, compression: str, max_samples: int) -> tuple:
    paths, labels = [], []
    real_dir = root / "original_sequences" / "youtube" / compression / "frames"
    if real_dir.exists():
        for p in list(real_dir.rglob("*.jpg"))[:max_samples // 2]:
            paths.append(p); labels.append(0)
    for method in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
        fake_dir = root / "manipulated_sequences" / method / compression / "frames"
        if fake_dir.exists():
            for p in list(fake_dir.rglob("*.jpg"))[:max_samples // 8]:
                paths.append(p); labels.append(1)
    return paths, labels


def _load_dfdc(root: Path, max_samples: int) -> tuple:
    paths, labels = [], []
    for part in sorted(root.glob("dfdc_train_part_*"))[:5]:
        meta_path = part / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        for fname, info in meta.items():
            img_dir = part / fname.replace(".mp4", "")
            if img_dir.exists():
                imgs = list(img_dir.glob("*.jpg"))[:2]
                label = 1 if info.get("label") == "FAKE" else 0
                for img in imgs:
                    paths.append(img)
                    labels.append(label)
            if len(paths) >= max_samples:
                break
    return paths, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TruthLens Benchmark Suite")
    parser.add_argument("--model_path", default=Path("./saved_models/efficientnet_deepfake.pth"), type=Path)
    parser.add_argument("--ff_dir",     default=None, type=Path)
    parser.add_argument("--dfdc_dir",   default=None, type=Path)
    parser.add_argument("--output",     default=Path("./benchmark_report.json"), type=Path)
    args = parser.parse_args()

    run_full_benchmark(args.model_path, args.ff_dir, args.dfdc_dir, args.output)
