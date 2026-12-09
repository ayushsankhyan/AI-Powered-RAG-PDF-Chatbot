"""Regenerate the bundled synthetic PDFs (requires PyMuPDF)."""

from pathlib import Path

import pymupdf


def write_pdf(name: str, pages: list[str]) -> None:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page(width=595, height=842)
        page.insert_textbox(
            pymupdf.Rect(54, 56, 541, 786),
            text,
            fontsize=12,
            fontname="helv",
            lineheight=1.5,
        )
    document.save(Path(__file__).with_name(name))
    document.close()


write_pdf("water_quality_sample.pdf", [
    "SYNTHETIC TRAINING DOCUMENT — NOT A REAL TEST RESULT\n"
    "Community Water Quality Summary\n\n"
    "Sample site: North Demonstration Park\n"
    "Collection date: 2026-04-12\n"
    "The measured pH was 7.2. The turbidity measurement was 0.4 NTU.\n"
    "Lead was below the laboratory reporting limit of 0.001 mg/L.\n"
    "These fictional values were created only to demonstrate document search.\n",
    "SYNTHETIC TRAINING DOCUMENT — NOT A REAL TEST RESULT\n"
    "Sampling Notes\n\n"
    "A single sample was collected from the demonstration fountain after a two-minute flush.\n"
    "The report does not include results for bacteria, pesticides, or other metals.\n"
    "A qualified environmental laboratory should be consulted for real water safety decisions.\n",
])

write_pdf("energy_audit_sample.pdf", [
    "SYNTHETIC TRAINING DOCUMENT\n"
    "Office Energy Audit Summary\n\n"
    "Building: Example Learning Center\n"
    "Audit period: January to March 2026\n"
    "Recorded electricity use was 18,400 kWh for the quarter.\n"
    "Heating and cooling accounted for an estimated 52 percent of consumption.\n"
    "The estimate is fictional and is provided for software testing only.\n",
    "SYNTHETIC TRAINING DOCUMENT\n"
    "Recommended follow-up\n\n"
    "The audit suggests reviewing the HVAC schedule and replacing hallway lighting with LEDs.\n"
    "No cost estimate or projected savings were included in this sample.\n"
    "The report does not identify a facility manager or implementation deadline.\n",
])
