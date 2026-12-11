"""Generate the synthetic sample PDFs used by the eval set and the demo.

The company and every figure are fictional, written for this project, so the corpus can be
committed and redistributed. Run: python scripts/make_sample_docs.py
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "evals" / "data"

DOCS: dict[str, list[tuple[str, list[str]]]] = {
    "northwind_employee_handbook.pdf": [
        (
            "Northwind Robotics Employee Handbook 2026",
            [
                "This handbook applies to all full-time employees of Northwind Robotics Pvt. Ltd. "
                "from 1 January 2026. It replaces the 2024 edition.",
                "Northwind Robotics was founded in 2017 in Pune and builds autonomous mobile "
                "robots for warehouses. The company has offices in Pune, Bengaluru and Rotterdam.",
            ],
        ),
        (
            "Working hours and remote work",
            [
                "Core collaboration hours are 11:00 to 16:00 India Standard Time, Monday to Friday. "
                "Outside core hours employees plan their own schedule.",
                "Employees may work remotely up to three days per week. Engineers on the robot "
                "assembly line must be on site at least four days per week.",
                "A home office allowance of INR 25,000 is paid once in an employee's first year "
                "to buy a chair, desk or monitor.",
            ],
        ),
        (
            "Leave policy",
            [
                "Every employee receives 24 days of paid annual leave per calendar year. Up to 8 "
                "unused days can be carried over to the next year; the rest lapse on 31 December.",
                "Sick leave is 12 days per year and does not carry over. A medical certificate is "
                "required for sick leave longer than 3 consecutive days.",
                "Parental leave is 26 weeks for the primary caregiver and 6 weeks for the "
                "secondary caregiver, both fully paid.",
            ],
        ),
        (
            "Learning budget and expenses",
            [
                "Each employee has a learning budget of INR 60,000 per year for courses, "
                "certifications and conferences. Unused budget does not roll over.",
                "Travel expenses must be submitted within 30 days of the trip through the Ledger "
                "app. Claims above INR 50,000 need approval from a director.",
                "Economy class is the default for flights shorter than 6 hours; premium economy "
                "is allowed for longer flights.",
            ],
        ),
        (
            "Security and equipment",
            [
                "Laptops must use full-disk encryption and lock after 5 minutes of inactivity. "
                "Lost devices must be reported to the IT helpdesk within 24 hours.",
                "Production robot firmware may only be signed from the build server in the Pune "
                "office. Personal devices must never hold signing keys.",
            ],
        ),
    ],
    "northwind_r7_product_spec.pdf": [
        (
            "Northwind R7 Autonomous Mobile Robot: Product Specification",
            [
                "The R7 is Northwind's third-generation autonomous mobile robot for goods-to-person "
                "picking in warehouses. It replaced the R5 in March 2026.",
                "Document version 2.1, owned by the Hardware Product team.",
            ],
        ),
        (
            "Physical specifications",
            [
                "Payload capacity: 600 kg. Top speed: 2.0 metres per second when loaded and "
                "2.5 metres per second when empty.",
                "Dimensions: 1,150 mm long, 780 mm wide and 340 mm high. Weight without payload: "
                "142 kg.",
                "The R5, by comparison, carried 450 kg at a top speed of 1.6 metres per second.",
            ],
        ),
        (
            "Battery and charging",
            [
                "The R7 uses a 48 V lithium iron phosphate battery pack rated at 2.4 kWh. A full "
                "charge gives 10 hours of mixed operation.",
                "Opportunity charging on a dock takes the battery from 20 percent to 80 percent in "
                "35 minutes. The pack is rated for 4,000 charge cycles.",
            ],
        ),
        (
            "Navigation and safety",
            [
                "Navigation uses two 360-degree lidar sensors and a downward camera reading "
                "fiducial markers on the floor. Positioning accuracy is plus or minus 10 mm.",
                "The robot stops within 0.5 metres from top speed when an obstacle is detected. "
                "It is certified to ISO 3691-4 for driverless industrial trucks.",
            ],
        ),
        (
            "Pricing and warranty",
            [
                "List price per R7 unit is USD 38,500. Fleet orders of 50 units or more receive a "
                "12 percent volume discount.",
                "The standard warranty is 3 years on the chassis and 2 years on the battery pack. "
                "An extended 5-year service plan costs USD 4,200 per unit.",
            ],
        ),
    ],
    "northwind_annual_report_fy2026.pdf": [
        (
            "Northwind Robotics Annual Report, Fiscal Year 2026",
            [
                "Fiscal year 2026 ran from 1 April 2025 to 31 March 2026.",
                "Letter from the CEO, Meera Kulkarni: this was the year the R7 moved from pilot to "
                "volume production, and the year we crossed one thousand robots in the field.",
            ],
        ),
        (
            "Financial highlights",
            [
                "Revenue grew to INR 412 crore in FY2026 from INR 298 crore in FY2025.",
                "Gross margin improved to 41 percent from 36 percent, driven by lower battery costs "
                "and in-house motor controllers.",
                "The company reported its first positive operating profit, INR 18 crore, compared "
                "with an operating loss of INR 22 crore in FY2025.",
            ],
        ),
        (
            "Operations",
            [
                "Northwind shipped 1,140 robots in FY2026, of which 860 were R7 units. The installed "
                "base reached 2,310 robots across 74 customer sites.",
                "Headcount grew from 520 to 640 employees. The Rotterdam office opened in "
                "September 2025 to support European customers.",
            ],
        ),
        (
            "Customers and markets",
            [
                "The largest customer, a grocery retailer, accounted for 14 percent of revenue. "
                "Europe contributed 22 percent of revenue, up from 9 percent.",
                "Customer fleet uptime averaged 99.2 percent over the year.",
            ],
        ),
        (
            "Outlook and risks",
            [
                "For FY2027 the company targets revenue of INR 560 crore and plans to launch the "
                "R7 Cold variant for freezer warehouses operating at minus 25 degrees Celsius.",
                "Key risks are lithium price volatility, dependence on a single lidar supplier, "
                "and the pace of warehouse automation spending in Europe.",
            ],
        ),
    ],
}


def build(path: Path, pages: list[tuple[str, list[str]]]) -> None:
    styles = getSampleStyleSheet()
    story = []
    for i, (heading, paragraphs) in enumerate(pages):
        story.append(Paragraph(heading, styles["Heading1"]))
        story.append(Spacer(1, 12))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 8))
        if i < len(pages) - 1:
            story.append(PageBreak())
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=pages[0][0], author="docmind samples")
    doc.build(story)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, pages in DOCS.items():
        build(OUT / name, pages)
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
