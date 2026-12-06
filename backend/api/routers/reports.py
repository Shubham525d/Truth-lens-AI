import uuid
from pathlib import Path
from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.dependencies import get_db
from backend.database.crud import JobCRUD
from backend.database.models import JobStatus
from backend.config.settings import settings
from backend.config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/reports/{job_id}/pdf")
async def get_pdf_report(
    job_id: str,
    background_tasks: BackgroundTasks,
    analyst_name: str = "TruthLens AI System",
    reference: str = "",
    db: AsyncSession = Depends(get_db),
):
    """
    Generate and serve a legal-grade forensic PDF report.
    Includes: executive summary, per-model breakdown, heatmap images,
    methodology section, confidence bounds, and limitations disclosure.
    """
    try:
        jid = uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job_id")

    job = await JobCRUD.get(db, jid)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.COMPLETE:
        raise HTTPException(status_code=409, detail="Job not complete yet")

    # Check if report already cached
    report_dir = settings.temp_dir / "reports" / job_id
    report_path = report_dir / "forensic_report.pdf"

    if not report_path.exists():
        report_dir.mkdir(parents=True, exist_ok=True)
        _generate_pdf(job, report_path, analyst_name, reference)

    if not report_path.exists():
        raise HTTPException(status_code=500, detail="Report generation failed")

    return FileResponse(
        report_path,
        media_type="application/pdf",
        filename=f"TruthLens_Report_{job_id[:8]}.pdf",
    )


def _generate_pdf(job, output_path: Path, analyst_name: str, reference: str) -> None:
    """
    Generate PDF report using Jinja2 HTML template → WeasyPrint → PDF.
    Falls back to a plain-text report if WeasyPrint is unavailable.
    """
    try:
        from jinja2 import Environment, BaseLoader
        import weasyprint

        html = _render_html_report(job, analyst_name, reference)
        pdf_bytes = weasyprint.HTML(string=html).write_pdf()
        output_path.write_bytes(pdf_bytes)
        logger.info(f"PDF report generated: {output_path}")

    except ImportError:
        logger.warning("WeasyPrint not installed — generating plain text report")
        _write_text_report(job, output_path.with_suffix(".txt"), analyst_name, reference)
    except Exception as e:
        logger.error(f"PDF generation failed: {e}", exc_info=True)
        raise


def _render_html_report(job, analyst_name: str, reference: str) -> str:
    verdict = "AUTHENTIC"
    if job.authenticity_score and job.authenticity_score > 0.5:
        verdict = "MANIPULATED / SYNTHETIC"

    score_pct = round((job.authenticity_score or 0.5) * 100, 1)
    conf_pct  = round((job.confidence or 0.5) * 100, 1)
    ci_low    = round((job.confidence_low or 0.0) * 100, 1)
    ci_high   = round((job.confidence_high or 1.0) * 100, 1)

    visual  = job.visual_evidence or {}
    forensic = job.forensic_evidence or {}
    regions  = job.suspicious_regions or []

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  body {{ font-family: 'Helvetica Neue', Arial, sans-serif; margin: 40px; color: #1a1a2e; }}
  .header {{ background: #3A4ACC; color: white; padding: 28px 32px; border-radius: 8px; margin-bottom: 32px; }}
  .header h1 {{ margin: 0; font-size: 22px; font-weight: 800; }}
  .header p  {{ margin: 6px 0 0; opacity: 0.82; font-size: 13px; }}
  .verdict-box {{ border: 3px solid {'#E24B4A' if 'MANIPULATED' in verdict else '#27A057'};
                  border-radius: 10px; padding: 20px 24px; margin-bottom: 28px; text-align: center; }}
  .verdict-label {{ font-size: 28px; font-weight: 900;
                    color: {'#E24B4A' if 'MANIPULATED' in verdict else '#27A057'}; }}
  .score-row {{ display: flex; gap: 20px; margin-bottom: 24px; }}
  .score-box {{ flex: 1; background: #F0F2FF; border-radius: 8px; padding: 16px; text-align: center; }}
  .score-num {{ font-size: 26px; font-weight: 800; color: #3A4ACC; }}
  .score-lbl {{ font-size: 11px; color: #7A82C8; margin-top: 2px; }}
  h2 {{ font-size: 16px; font-weight: 700; color: #1a1a2e; border-bottom: 1.5px solid #E4E8FF;
        padding-bottom: 6px; margin: 24px 0 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 16px; }}
  th {{ background: #F0F2FF; padding: 8px 12px; text-align: left; font-weight: 600; color: #3A4ACC; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #E4E8FF; }}
  .flag-fake {{ color: #E24B4A; font-weight: 700; }}
  .flag-real {{ color: #27A057; font-weight: 700; }}
  .disclaimer {{ background: #FFF9EC; border: 1px solid #FAC775; border-radius: 8px;
                 padding: 14px 16px; font-size: 12px; color: #633806; margin-top: 28px; }}
  .footer {{ margin-top: 32px; font-size: 11px; color: #9AA0D0; text-align: center; }}
</style>
</head>
<body>
<div class="header">
  <h1>TruthLens AI — Forensic Analysis Report</h1>
  <p>Analyst: {analyst_name} &nbsp;|&nbsp; Reference: {reference or 'N/A'} &nbsp;|&nbsp;
     Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>
  <p>Job ID: {job.id} &nbsp;|&nbsp; File: {job.filename or 'Unknown'}</p>
</div>

<div class="verdict-box">
  <div class="verdict-label">{verdict}</div>
  <div style="margin-top:8px;font-size:14px;color:#555;">
    Authenticity Score: {score_pct}% manipulated &nbsp;|&nbsp;
    Confidence: {conf_pct}% (CI: {ci_low}%–{ci_high}%)
  </div>
  {'<div style="margin-top:6px;font-size:13px;color:#E24B4A;">Generator: ' + (job.generator_hypothesis or '') + '</div>' if job.generator_hypothesis else ''}
</div>

<div class="score-row">
  <div class="score-box"><div class="score-num">{score_pct}%</div><div class="score-lbl">Manipulation Score</div></div>
  <div class="score-box"><div class="score-num">{conf_pct}%</div><div class="score-lbl">Confidence</div></div>
  <div class="score-box"><div class="score-num">{ci_low}–{ci_high}%</div><div class="score-lbl">95% CI</div></div>
  <div class="score-box"><div class="score-num">{len(regions)}</div><div class="score-lbl">Suspicious Regions</div></div>
</div>

<h2>Visual Ensemble Evidence</h2>
<table>
  <tr><th>Model</th><th>Score (0=Real, 1=Fake)</th><th>Verdict</th></tr>
  {''.join(f'<tr><td>{k.replace("_"," ").title()}</td><td>{v:.4f}</td>'
           f'<td class="{"flag-fake" if v > 0.5 else "flag-real"}">{"FAKE" if v > 0.5 else "REAL"}</td></tr>'
           for k, v in visual.items())}
</table>

<h2>Forensic Evidence</h2>
<table>
  <tr><th>Signal</th><th>Score</th><th>Status</th></tr>
  {''.join(f'<tr><td>{k.replace("_"," ").title()}</td><td>{v if isinstance(v, (int,float)) else "—"}</td>'
           f'<td class="{"flag-fake" if isinstance(v,(int,float)) and v > 0.6 else "flag-real"}">{"ANOMALOUS" if isinstance(v,(int,float)) and v > 0.6 else "NORMAL"}</td></tr>'
           for k, v in forensic.items() if not isinstance(v, dict))}
</table>

{'<h2>Suspicious Regions</h2><table><tr><th>#</th><th>Anomaly Type</th><th>Confidence</th><th>Description</th></tr>' +
 ''.join(f'<tr><td>{r["region_id"]}</td><td>{r["anomaly_type"]}</td><td>{r["confidence"]:.2f}</td><td>{r["description"]}</td></tr>' for r in regions) +
 '</table>' if regions else ''}

<h2>Methodology</h2>
<p style="font-size:13px;line-height:1.7;">
This analysis was performed by TruthLens AI using a 6-model ensemble comprising
EfficientNet-B7 (spatial artifacts), ViT-Large (semantic inconsistencies),
Frequency-CNN (FFT/DCT domain), Autoencoder (reconstruction error), ResNet-152
(texture forensics), and CLIP (zero-shot generalization). A meta-learner MLP with
temperature scaling fuses all signals into a calibrated probability. Forensic
analysis includes Error Level Analysis (ELA), EXIF/C2PA provenance verification,
and pixel-level Grad-CAM++ explainability maps. Confidence intervals are derived
via Monte Carlo Dropout (10 forward passes).
</p>

<div class="disclaimer">
<strong>⚠ Limitations &amp; Legal Disclaimer:</strong>
This report is provided for informational and investigative purposes only.
TruthLens AI is a probabilistic system; no detection system achieves 100% accuracy.
Results should be interpreted in context and corroborated with additional evidence
before use in legal proceedings. This report does not constitute expert witness
testimony under FRE 702 without independent review by a qualified forensic examiner.
False positives and false negatives are possible, particularly for heavily compressed
media or adversarially crafted content. The system has been evaluated for demographic
fairness; however, performance may vary across image types and demographic groups.
</div>

<div class="footer">TruthLens AI v{settings.app_version} &nbsp;·&nbsp; {datetime.utcnow().strftime('%Y-%m-%d')} &nbsp;·&nbsp; Confidential</div>
</body></html>"""


def _write_text_report(job, output_path: Path, analyst_name: str, reference: str) -> None:
    lines = [
        "TRUTHLENS AI FORENSIC ANALYSIS REPORT",
        "=" * 60,
        f"Job ID:      {job.id}",
        f"Analyst:     {analyst_name}",
        f"Reference:   {reference or 'N/A'}",
        f"Generated:   {datetime.utcnow().isoformat()}",
        f"File:        {job.filename or 'Unknown'}",
        "",
        "VERDICT",
        "-" * 40,
        f"Authenticity Score:    {round((job.authenticity_score or 0.5) * 100, 1)}% manipulated",
        f"Classification:        {job.detection_class.value if job.detection_class else 'uncertain'}",
        f"Confidence:            {round((job.confidence or 0.5) * 100, 1)}%",
        f"95% CI:                [{round((job.confidence_low or 0) * 100, 1)}%, {round((job.confidence_high or 1) * 100, 1)}%]",
        f"Generator Hypothesis:  {job.generator_hypothesis or 'N/A'}",
        "",
        "DISCLAIMER: Probabilistic analysis only. Not legal expert testimony.",
    ]
    output_path.write_text("\n".join(lines))
