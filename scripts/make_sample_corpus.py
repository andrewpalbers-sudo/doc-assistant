"""Build a messy, mixed-format test corpus for a fictional company, Northwind Outfitters.

It mixes PDF, Word, HTML, Markdown and text files, hides specific facts deep inside long
documents, and includes an OUTDATED policy that contradicts the current one, so retrieval
and citations are tested the way real company drives behave.

    python scripts/make_sample_corpus.py            -> writes data/sample_corpus/
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample_corpus")
BULK_DOCS = int(sys.argv[2]) if len(sys.argv) > 2 else 10  # 10 manuals ~ 460 extra pages
rng = random.Random(7)

FILLER_TOPICS = [
    ("Store operations", ["opening checklists", "cash drawer counts", "fitting room standards", "visual merchandising resets"]),
    ("Inventory", ["cycle counts", "shrink reporting", "receiving discrepancies", "seasonal markdown cadence"]),
    ("Customer service", ["tone guidelines", "escalation paths", "loyalty account questions", "gift card balance checks"]),
    ("Facilities", ["HVAC maintenance windows", "after-hours alarm codes procedure", "snow removal vendors", "lighting retrofits"]),
    ("Training", ["new hire shadowing", "product knowledge modules", "quarterly compliance refreshers", "manager certification"]),
]


def filler(n_paras: int) -> list[str]:
    paras = []
    for _ in range(n_paras):
        area, items = rng.choice(FILLER_TOPICS)
        a, b = rng.sample(items, 2)
        paras.append(
            f"{area}: teams should review {a} and {b} at the start of each period. Store leads record "
            f"exceptions in the weekly report, and regional managers follow up within {rng.randint(2, 9)} business days. "
            f"Where local rules differ, the stricter rule applies. Questions go to the {area.lower()} lead for the region."
        )
    return paras


# ----- documents: (title, list of pages, each page a list of paragraphs) -----

def refund_policy_current():
    pages = [filler(5) for _ in range(9)]
    pages[0] = ["Northwind Outfitters Returns and Refund Policy. Effective March 1, 2026. This policy replaces all earlier versions."] + filler(3)
    pages[3] = filler(2) + [
        "Standard returns: Customers may return unworn items with tags within 45 days of delivery for a full refund to the original payment method.",
        "Refunds are issued within 5 business days after the warehouse receives the item. Original shipping fees are not refunded unless the item arrived damaged or incorrect.",
    ] + filler(1)
    pages[4] = filler(1) + [
        "Final sale items, including clearance marked 70% off or more, gift cards and personalized embroidery orders, cannot be returned or refunded.",
        "Northwind Rewards Gold members receive free return shipping labels; all other customers pay a $7.95 return label fee deducted from the refund.",
    ] + filler(2)
    pages[6] = filler(2) + [
        "Holiday extension: items purchased between November 15 and December 24 may be returned until January 31 of the following year.",
    ] + filler(2)
    return pages


def refund_policy_2023():
    pages = [filler(5) for _ in range(4)]
    pages[0] = ["Northwind Outfitters Return Policy (2023 edition). Superseded documents are kept for audit purposes."] + filler(2)
    pages[1] = filler(1) + [
        "Customers may return items within 30 days of purchase for store credit or a refund. Refunds take up to 14 business days.",
    ] + filler(2)
    return pages


def handbook():
    pages = [filler(6) for _ in range(14)]
    pages[0] = ["Northwind Outfitters Employee Handbook, 2026."] + filler(3)
    pages[5] = filler(2) + [
        "Paid time off: full-time employees accrue 1.5 days of PTO per month, up to a maximum balance of 30 days. Part-time employees accrue PTO in proportion to scheduled hours.",
        "Unused PTO above the 30-day cap stops accruing; it is not paid out except where state law requires.",
    ] + filler(2)
    pages[9] = filler(2) + [
        "Parental leave: employees with 12 months of service receive 14 weeks of paid parental leave at full base pay, usable within the first year after birth or adoption.",
    ] + filler(2)
    pages[11] = filler(1) + [
        "Expense reimbursement: submit receipts in Expensify within 30 days. Meals while traveling are reimbursed up to $65 per day; alcohol is never reimbursed.",
    ] + filler(2)
    return pages


def security_policy():
    pages = [filler(4) for _ in range(6)]
    pages[0] = ["# Northwind Information Security Policy", "Owner: IT Security. Applies to all employees and contractors."] + filler(2)
    pages[2] = filler(1) + [
        "## Passwords and MFA",
        "Passwords must be at least 14 characters. Multi-factor authentication is required for email, the HR system and all finance tools. Passwords are never shared, including with IT staff.",
        "## Incident reporting",
        "Report a lost laptop or suspected phishing to security@northwind.example within 1 hour of discovery.",
    ] + filler(1)
    return pages


def shipping_faq():
    pages = [filler(4) for _ in range(5)]
    pages[1] = filler(1) + [
        "How long does shipping take? Standard shipping takes 3 to 7 business days within the contiguous US. Expedited shipping takes 2 business days and costs $14.",
        "Do you ship internationally? We ship to Canada and the United Kingdom only. Duties are paid by the customer.",
    ] + filler(1)
    pages[3] = filler(1) + [
        "Free shipping: orders over $99 ship free with standard shipping. Gold members get free expedited shipping on every order.",
    ] + filler(2)
    return pages


def vendor_contract():
    pages = [filler(5) for _ in range(8)]
    pages[0] = ["MASTER SUPPLY AGREEMENT between Northwind Outfitters and Cascade Textile Mills, dated June 3, 2025."] + filler(2)
    pages[4] = filler(2) + [
        "Section 7.2 Payment terms. Northwind will pay undisputed invoices net 45 days from receipt. Late payments accrue interest at 1% per month.",
        "Section 7.4 Termination. Either party may terminate for convenience with 90 days written notice.",
    ] + filler(1)
    return pages


def board_memo():
    pages = [filler(5) for _ in range(6)]
    pages[0] = ["Northwind Outfitters - Q3 2026 Board Memo (Confidential)."] + filler(2)
    pages[2] = filler(1) + [
        "Q3 results: net revenue was $48.2 million, up 11% year over year. E-commerce was 37% of revenue. Return rate rose to 18.4% from 16.9%, driven by footwear.",
        "Management recommends opening two stores in Boise and Spokane in 2027, subject to lease terms.",
    ] + filler(1)
    return pages


# ----- writers -----

def write_pdf(path: Path, pages):
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = []
    for i, page in enumerate(pages):
        for para in page:
            story += [Paragraph(para, styles["BodyText"]), Spacer(1, 6)]
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=letter).build(story)


def write_docx(path: Path, pages):
    import docx

    d = docx.Document()
    for page in pages:
        for para in page:
            d.add_paragraph(para)
        d.add_page_break()
    t = d.add_table(rows=3, cols=2)
    for r, (a, b) in enumerate([("Benefit", "Detail"), ("401(k) match", "100% of the first 4% of salary"), ("Commuter benefit", "$150 per month pre-tax")]):
        t.cell(r, 0).text, t.cell(r, 1).text = a, b
    d.save(str(path))


def write_html(path: Path, pages):
    body = "".join("<section>" + "".join(f"<p>{p}</p>" for p in pg) + "</section>" for pg in pages)
    path.write_text(f"<html><head><title>Shipping FAQ</title><style>p{{}}</style></head><body><h1>Shipping FAQ</h1>{body}</body></html>", encoding="utf-8")


def write_text(path: Path, pages):
    path.write_text("\n\n".join("\n\n".join(pg) for pg in pages), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "policies").mkdir(exist_ok=True)
    (OUT / "archive").mkdir(exist_ok=True)
    write_pdf(OUT / "policies" / "Refund_Policy_2026.pdf", refund_policy_current())
    write_pdf(OUT / "archive" / "Return_Policy_2023_OLD.pdf", refund_policy_2023())
    write_docx(OUT / "Employee_Handbook_2026.docx", handbook())
    write_text(OUT / "policies" / "infosec_policy.md", security_policy())
    write_html(OUT / "shipping_faq.html", shipping_faq())
    write_text(OUT / "Cascade_Textile_MSA.txt", vendor_contract())
    write_pdf(OUT / "Q3_2026_Board_Memo.pdf", board_memo())
    # Bulk: regional operations manuals full of plausible but irrelevant text, so the
    # corpus is ~500 pages and the facts above become needles in a haystack.
    (OUT / "ops_manuals").mkdir(exist_ok=True)
    for i in range(1, BULK_DOCS + 1):
        pages = [filler(6) for _ in range(rng.randint(40, 52))]
        pages[0] = [f"Regional Operations Manual, Region {i}."] + pages[0]
        write_pdf(OUT / "ops_manuals" / f"Region_{i:02d}_Operations_Manual.pdf", pages)
    print(f"Sample corpus written to {OUT.resolve()}")


if __name__ == "__main__":
    main()
