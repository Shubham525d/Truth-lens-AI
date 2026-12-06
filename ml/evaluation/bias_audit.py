"""
TruthLens AI — Demographic Bias Audit
NON-NEGOTIABLE before any model deployment.

Evaluates fairness across:
  - Gender (male/female/non-binary)
  - Skin tone (Fitzpatrick scale 1–6)
  - Age group (18-30, 31-50, 51-70, 70+)

Flags any stratum where FPR or FNR differs > 5% from overall.
Generates a bias report with mitigation recommendations.

Usage:
  python bias_audit.py --model_path saved_models/efficientnet_deepfake.pth \
                       --test_dir dataset/bias_test \
                       --output bias_report.json
"""

import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import torch
import cv2
from sklearn.metrics import roc_auc_score, confusion_matrix
from config.logging_config import get_logger

logger = get_logger(__name__)

FITZPATRICK_LABELS = {
    1: "Type I — Very fair",
    2: "Type II — Fair",
    3: "Type III — Medium",
    4: "Type IV — Olive",
    5: "Type V — Brown",
    6: "Type VI — Dark brown/black",
}

DISPARITY_THRESHOLD = 0.05   # 5% max allowed disparity


@dataclass
class StratumResult:
    stratum_name: str
    stratum_value: str
    n_samples: int
    n_real: int
    n_fake: int
    fpr: float                  # False Positive Rate (real classified as fake)
    fnr: float                  # False Negative Rate (fake classified as real)
    auc: float
    fpr_disparity: float        # Diff from overall FPR
    fnr_disparity: float        # Diff from overall FNR
    flagged: bool               # True if disparity > threshold


@dataclass
class BiasReport:
    model_path: str
    test_date: str
    overall_fpr: float
    overall_fnr: float
    overall_auc: float
    total_samples: int
    strata_results: List[StratumResult]
    flagged_strata: List[str]
    passed: bool
    recommendations: List[str]


class BiasAuditor:
    """
    Runs stratified evaluation on a labelled test set with demographic metadata.

    Expected directory structure:
      test_dir/
        real/
          image_001.jpg          ← with sidecar metadata: image_001.json
        fake/
          image_002.jpg
    
    Sidecar JSON schema:
      {"fitzpatrick": 3, "gender": "female", "age_group": "31-50"}
    """

    def __init__(self, model, device: torch.device, img_size: int = 224):
        self.model = model
        self.device = device
        self.img_size = img_size
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def run(self, test_dir: Path) -> BiasReport:
        logger.info(f"Running bias audit on {test_dir}")
        samples = self._load_samples(test_dir)

        if not samples:
            raise ValueError(f"No samples found in {test_dir}. Check directory structure.")

        logger.info(f"Loaded {len(samples)} samples with metadata")

        # Get predictions for all samples
        all_scores, all_labels, all_meta = [], [], []
        for path, label, meta in samples:
            score = self._predict(path)
            all_scores.append(score)
            all_labels.append(label)
            all_meta.append(meta)

        all_scores  = np.array(all_scores)
        all_labels  = np.array(all_labels)
        threshold   = 0.5

        # Overall metrics
        preds = (all_scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(all_labels, preds, labels=[0, 1]).ravel()
        overall_fpr = fp / (fp + tn + 1e-8)
        overall_fnr = fn / (fn + tp + 1e-8)
        overall_auc = roc_auc_score(all_labels, all_scores) if len(set(all_labels)) > 1 else 0.5

        logger.info(
            f"Overall — FPR: {overall_fpr:.4f}  FNR: {overall_fnr:.4f}  AUC: {overall_auc:.4f}"
        )

        # Stratified analysis
        strata_results = []
        flagged_strata = []

        for dim, values in [
            ("fitzpatrick", [str(i) for i in range(1, 7)]),
            ("gender",      ["male", "female", "non-binary", "unknown"]),
            ("age_group",   ["18-30", "31-50", "51-70", "70+"]),
        ]:
            for val in values:
                indices = [
                    i for i, m in enumerate(all_meta)
                    if str(m.get(dim, "")) == val
                ]
                if len(indices) < 10:
                    continue   # Too few samples — skip stratum

                s_scores = all_scores[indices]
                s_labels = all_labels[indices]
                s_preds  = (s_scores >= threshold).astype(int)

                try:
                    tn_s, fp_s, fn_s, tp_s = confusion_matrix(
                        s_labels, s_preds, labels=[0, 1]
                    ).ravel()
                except ValueError:
                    continue

                s_fpr = fp_s / (fp_s + tn_s + 1e-8)
                s_fnr = fn_s / (fn_s + tp_s + 1e-8)
                s_auc = roc_auc_score(s_labels, s_scores) if len(set(s_labels)) > 1 else 0.5

                fpr_disparity = abs(s_fpr - overall_fpr)
                fnr_disparity = abs(s_fnr - overall_fnr)
                flagged = fpr_disparity > DISPARITY_THRESHOLD or fnr_disparity > DISPARITY_THRESHOLD

                label_str = (
                    FITZPATRICK_LABELS.get(int(val), val)
                    if dim == "fitzpatrick" and val.isdigit()
                    else val
                )

                result = StratumResult(
                    stratum_name=dim,
                    stratum_value=label_str,
                    n_samples=len(indices),
                    n_real=int((s_labels == 0).sum()),
                    n_fake=int((s_labels == 1).sum()),
                    fpr=round(s_fpr, 4),
                    fnr=round(s_fnr, 4),
                    auc=round(s_auc, 4),
                    fpr_disparity=round(fpr_disparity, 4),
                    fnr_disparity=round(fnr_disparity, 4),
                    flagged=flagged,
                )
                strata_results.append(result)

                status = "⚠️  FLAGGED" if flagged else "✅  OK"
                logger.info(
                    f"  {dim}={val:<20} n={len(indices):>4} "
                    f"FPR={s_fpr:.4f}(Δ{fpr_disparity:.4f}) "
                    f"FNR={s_fnr:.4f}(Δ{fnr_disparity:.4f}) "
                    f"AUC={s_auc:.4f}  {status}"
                )

                if flagged:
                    flagged_strata.append(f"{dim}={label_str}")

        recommendations = self._build_recommendations(strata_results, overall_fpr, overall_fnr)
        passed = len(flagged_strata) == 0

        return BiasReport(
            model_path="",
            test_date=__import__("datetime").datetime.utcnow().isoformat(),
            overall_fpr=round(overall_fpr, 4),
            overall_fnr=round(overall_fnr, 4),
            overall_auc=round(overall_auc, 4),
            total_samples=len(samples),
            strata_results=strata_results,
            flagged_strata=flagged_strata,
            passed=passed,
            recommendations=recommendations,
        )

    def _load_samples(self, test_dir: Path) -> List[Tuple[Path, int, dict]]:
        samples = []
        for label_name, label_idx in [("real", 0), ("fake", 1), ("manipulated", 1)]:
            cls_dir = test_dir / label_name
            if not cls_dir.exists():
                continue
            for img_path in cls_dir.glob("*.jpg"):
                meta_path = img_path.with_suffix(".json")
                meta = {}
                if meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text())
                    except Exception:
                        pass
                samples.append((img_path, label_idx, meta))
        return samples

    @torch.no_grad()
    def _predict(self, path: Path) -> float:
        img = cv2.imread(str(path))
        if img is None:
            return 0.5
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        # Probability of being non-authentic (fake or manipulated)
        return float(1.0 - probs[0])

    def _build_recommendations(
        self,
        results: List[StratumResult],
        overall_fpr: float,
        overall_fnr: float,
    ) -> List[str]:
        recs = []
        flagged = [r for r in results if r.flagged]

        if not flagged:
            recs.append("No significant bias detected across evaluated demographic strata.")
            return recs

        high_fpr = [r for r in flagged if r.fpr_disparity > DISPARITY_THRESHOLD]
        high_fnr = [r for r in flagged if r.fnr_disparity > DISPARITY_THRESHOLD]

        if high_fpr:
            strata_str = ", ".join(f"{r.stratum_name}={r.stratum_value}" for r in high_fpr)
            recs.append(
                f"High false positive rate for: {strata_str}. "
                "Recommendation: oversample real images from these demographic groups in training data."
            )

        if high_fnr:
            strata_str = ", ".join(f"{r.stratum_name}={r.stratum_value}" for r in high_fnr)
            recs.append(
                f"High false negative rate (missed fakes) for: {strata_str}. "
                "Recommendation: collect more manipulated examples from these groups. "
                "Consider demographic-stratified loss weighting."
            )

        fitz_flagged = [r for r in flagged if r.stratum_name == "fitzpatrick"]
        if fitz_flagged:
            recs.append(
                "Skin tone disparities detected. Fitzpatrick scale bias is a documented issue "
                "in facial recognition systems. Ensure training set has ≥10% representation "
                "from Fitzpatrick types IV-VI and audit training data sourcing."
            )

        recs.append(
            "Before deployment: re-run this audit after any model update. "
            "Document all flagged strata in the model card and report to stakeholders."
        )
        return recs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TruthLens Bias Audit")
    parser.add_argument("--model_path", required=True, type=Path)
    parser.add_argument("--test_dir",   required=True, type=Path)
    parser.add_argument("--output",     default="bias_report.json", type=Path)
    parser.add_argument("--img_size",   default=224, type=int)
    args = parser.parse_args()

    import timm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model — using EfficientNet-B7 head as default
    model = timm.create_model("efficientnet_b7", pretrained=False, num_classes=3)
    if args.model_path.exists():
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        logger.info(f"Loaded weights from {args.model_path}")
    model.eval().to(device)

    auditor = BiasAuditor(model, device, args.img_size)
    report  = auditor.run(args.test_dir)
    report.model_path = str(args.model_path)

    output = args.output
    with open(output, "w") as f:
        json.dump(asdict(report), f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"Bias Audit Complete — {'PASSED ✅' if report.passed else 'FAILED ⚠️'}")
    logger.info(f"Overall AUC: {report.overall_auc:.4f}")
    logger.info(f"Flagged strata: {len(report.flagged_strata)}")
    for rec in report.recommendations:
        logger.info(f"  → {rec}")
    logger.info(f"Full report: {output}")
    logger.info("="*60)

    if not report.passed:
        exit(1)   # Non-zero exit blocks CI/CD pipeline
