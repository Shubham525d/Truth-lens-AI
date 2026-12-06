from fastapi import (
    APIRouter,
    UploadFile,
    File
)

from backend.core.forensic_pipeline import (
    analyze_media
)

from backend.core.report_engine import (
    ReportEngine
)
from backend.database.report_service import (
    save_report
)
from backend.utils.file_handler import (
    save_file
)

from backend.utils.pdf_exporter import (
    generate_pdf_report
)


router = APIRouter()


@router.post("/analyze")

async def analyze(
    file: UploadFile = File(...)
):

    # =========================
    # SAVE FILE
    # =========================

    file_path = await save_file(file)

    # =========================
    # RUN FORENSIC ANALYSIS
    # =========================

    analysis = analyze_media(
        file_path,
        media_type="image"
    )

    # =========================
    # BUILD REPORT
    # =========================

    report = ReportEngine().build_report(
        analysis
    )

    # =========================
    # GENERATE PDF
    # =========================

    pdf_path = generate_pdf_report(
        report,
        "outputs/report.pdf"
    )

    report["pdf_path"] = pdf_path

    # =========================
    # RETURN FINAL RESPONSE
    # =========================

    return report