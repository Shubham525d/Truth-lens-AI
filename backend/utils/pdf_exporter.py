from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

from reportlab.lib.pagesizes import letter

import os


def generate_pdf_report(
    report,
    output_path
):

    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    elements = []

    # =========================
    # TITLE
    # =========================

    elements.append(
        Paragraph(
            "TruthLens AI Forensic Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 12))

    # =========================
    # BASIC INFO
    # =========================

    elements.append(
        Paragraph(
            f"Prediction: {report['prediction']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"Confidence: {report['confidence']}",
            styles["BodyText"]
        )
    )

    elements.append(
        Paragraph(
            f"Risk Level: {report['risk_level']}",
            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 12))

    # =========================
    # INDICATORS
    # =========================

    elements.append(
        Paragraph(
            "Indicators:",
            styles["Heading2"]
        )
    )

    for indicator in report["indicators"]:

        elements.append(
            Paragraph(
                f"• {indicator}",
                styles["BodyText"]
            )
        )

    elements.append(Spacer(1, 12))

    # =========================
    # RECOMMENDATION
    # =========================

    elements.append(
        Paragraph(
            f"Recommendation: "
            f"{report['recommendation']}",

            styles["BodyText"]
        )
    )

    elements.append(Spacer(1, 12))

    # =========================
    # HEATMAP
    # =========================

    heatmap_path = report.get(
        "heatmap_path"
    )

    if (
        heatmap_path and
        os.path.exists(heatmap_path)
    ):

        elements.append(
            Paragraph(
                "Forensic Heatmap",
                styles["Heading2"]
            )
        )

        heatmap = Image(
            heatmap_path,
            width=400,
            height=300
        )

        elements.append(heatmap)

    # =========================
    # BUILD PDF
    # =========================

    doc.build(elements)

    return output_path