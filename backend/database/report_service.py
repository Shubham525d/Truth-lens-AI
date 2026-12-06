from backend.database.report_model import (
    ReportModel
)


def save_report(db, report):

    db_report = ReportModel(

        filename=report.get(
            "filename",
            "unknown"
        ),

        prediction=report.get(
            "prediction"
        ),

        confidence=report.get(
            "confidence"
        ),

        risk_level=report.get(
            "risk_level"
        ),

        pdf_path=report.get(
            "pdf_path"
        ),

        heatmap_path=report.get(
            "heatmap_path"
        )
    )

    db.add(db_report)

    db.commit()

    db.refresh(db_report)

    return db_report