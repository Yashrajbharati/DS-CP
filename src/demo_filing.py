"""Generate a selectable-text filing for the Pune civil court walkthrough."""

from datetime import date
from io import BytesIO

from matplotlib.figure import Figure


def create_sample_filing(reference: str, filed: date) -> bytes:
    page = Figure(figsize=(8.27, 11.69))
    page.text(.1, .9, "Civil Court Pune", fontsize=24)
    page.text(.1, .85, "Fictional filing for the JUSTICE-RX demonstration", fontsize=12)
    lines = [
        "Before Civil Court Pune",
        f"Filing No: {reference}",
        f"Date of filing: {filed:%d/%m/%Y}",
        "Case type: r.c.s.",
        "Case type code: 4025",
        "Applicant: Sample Resident A",
        "Respondent: Sample Resident B",
        "Subject: Regular civil suit concerning access to a shared pathway.",
        "Requested action: Register the filing and schedule registry scrutiny.",
    ]
    for index, line in enumerate(lines):
        page.text(.1, .76 - index * .045, line, fontsize=11)
    buffer = BytesIO()
    page.savefig(buffer, format="pdf")
    return buffer.getvalue()
