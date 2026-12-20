"""Build presentation slides (report/slides.pdf), 16:9, ~12 slides / 10 min."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "experiments" / "figures"
PAGE = landscape((13.333 * inch, 7.5 * inch))

styles = getSampleStyleSheet()
title = ParagraphStyle("T", parent=styles["Title"], fontSize=34, leading=40,
                       alignment=TA_CENTER, textColor=colors.HexColor("#1a3a5c"))
subtitle = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=17,
                          leading=22, alignment=TA_CENTER)
h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=27, leading=31,
                    textColor=colors.HexColor("#1a3a5c"), spaceAfter=10)
speaker = ParagraphStyle("Spk", parent=styles["Normal"], fontSize=13,
                         textColor=colors.HexColor("#5a6d80"), spaceAfter=8)
bullet = ParagraphStyle("B", parent=styles["BodyText"], fontSize=16.5,
                        leading=22, leftIndent=18, bulletIndent=2, spaceAfter=7)
small = ParagraphStyle("Sm", parent=bullet, fontSize=14, leading=19)
cell = ParagraphStyle("C", parent=styles["Normal"], fontSize=12.5, leading=16)
cellh = ParagraphStyle("CH", parent=cell, fontName="Helvetica-Bold",
                       textColor=colors.white)


def P(text, style=bullet):
    return Paragraph(text, style)


def B(text):
    return Paragraph(text, bullet, bulletText="•")


def tbl(headers, rows, widths):
    data = [[Paragraph(h, cellh) for h in headers]]
    data += [[Paragraph(str(v), cell) for v in r] for r in rows]
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a5c")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9db3c8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#eef3f8")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def slide(*elements):
    return [*elements, PageBreak()]


story = []

# 1 title
story += slide(
    Spacer(1, 1.2 * inch),
    P("Car License Plate Detection", title),
    P("Classical Digital Image Processing — CSE281 Final Presentation", subtitle),
    Spacer(1, 0.5 * inch),
    P("Youssef George · Kerillos Younan · Nader Elsayed · Bassent Ekramy", subtitle),
    P("Alamein International University", subtitle),
)

# 2 problem (Youssef)
story += slide(
    P("1 · Problem, user, and metric", h1),
    P("Speaker: Youssef (~1 min)", speaker),
    B("<b>User:</b> traffic-monitoring operator — find the plate box before any reading step"),
    B("<b>Output:</b> plate bounding box, or “not found” (native resolution, ~20 ms/image)"),
    B("<b>Cost of error:</b> FN loses the vehicle record; FP wastes operator review — both count"),
    B("<b>Primary metric: F1 @ IoU ≥ 0.5</b> + precision/recall; IoU uses the all-GT denominator"),
    B("Baselines emit ≈11 boxes/image, so IoU alone is inflated — F1 is the honest comparator"),
    B("No machine learning anywhere — classical stages only"),
)

# 3 dataset/analysis (Kerillos)
story += slide(
    P("2 · Dataset and image analysis", h1),
    P("Speaker: Kerillos (~1.5 min)", speaker),
    B("Kaggle car-plate dataset (CC0): 433 images, 471 boxes; plates ≈98×35 px, aspect ≈2.9"),
    B("Fixed split: <b>303 dev (all tuning) / 130 test (used once)</b>, seed 42"),
    B("Low-contrast images: compressed histograms defeat fixed thresholds (Cars181: std 31)"),
    B("Illumination varies inside single images (quadrant spread up to 170 levels)"),
    B("Spectrum: character strokes live in the high-frequency halo — aggressive low-pass hurts"),
    B("Resolution binds, gray levels don’t: fails at 0.5× scale, works at 4 levels"),
)

# 4 pipelines (Bassent)
story += slide(
    P("3 · Pipelines A → B → C", h1),
    P("Speaker: Bassent (~1.5 min)", speaker),
    tbl(["Pipeline", "Stages", "Dev F1"],
        [["A", "Sobel magnitude → threshold 50", "0.040"],
         ["B", "+ Gaussian 5×5, Sobel-x edges, Otsu, 9×3 linking closing", "0.102"],
         ["C (final)", "+ wide closing 17×5, opening, hole fill, scored top-1", "0.399"]],
        [2.2 * inch, 6.5 * inch, 1.6 * inch]),
    Spacer(1, 0.25 * inch),
    B("Key choices, each dev-justified: <b>Sobel-x</b> (vertical strokes) · <b>Otsu on the edge map</b> · wide rect SE · score = area × fill × aspect × edge-density"),
)

# 5 stages success (Nader)
story += slide(
    P("4 · Enhancement, restoration &amp; frequency (compared honestly)", h1),
    P("Speaker: Nader (~1.5 min)", speaker),
    B("Enhancement preprocessing (hist-eq / CLAHE / gamma) <b>hurt</b> the final pipeline: F1 0.399 → 0.30 / 0.23 / 0.36"),
    B("Restoration (4 noises × 8 filters): <b>median k=3</b> best for salt-&amp;-pepper (+12.5 dB); <b>Gaussian k=3</b> best otherwise; max/min harmful"),
    B("Frequency: Gaussian LPF (D0=60) 27.7 dB &lt; spatial Gaussian 28.7 dB; ideal filters ring — spatial smoothing wins for a detector"),
    B("Final pipeline is robust to Gaussian noise (IoU flat to level 0.10) but not impulse noise → conditional median fix tested"),
)

# 6 numpy (Bassent + Nader quick)
story += slide(
    P("5 · NumPy implementations (each checked vs library)", h1),
    P("Speakers: Bassent &amp; Nader (~1 min)", speaker),
    B("Bassent: Otsu, Sobel, erosion/dilation/open/close, hole filling — hand patches + <i>array_equal</i>"),
    B("Nader: histogram equalisation (max diff 0), mean/median/Gaussian filters, Butterworth/Gaussian masks, FFT round-trip"),
    B("Kerillos: zero-padded convolution &amp; erosion · Youssef: vectorised IoU matrix + candidate ranking"),
    B("Border handling matched deliberately (reflect-101 alignment took mean-filter diff 63 → 0) — see Table 7 of the report"),
)

# 7 experiments (Kerillos)
story += slide(
    P("6 · Experiments &amp; ablations (dev set only)", h1),
    P("Speaker: Kerillos (~1.5 min)", speaker),
    B("One-factor-at-a-time around a fixed reference; 114 logged runs across detection, restoration, and frequency studies"),
    B("Morphology is decisive: F1 0.320 → <b>0.010</b> without it"),
    B("Sobel-x 0.320 ≫ full Sobel 0.057 &gt; LoG 0.038 · Otsu ≫ global/adaptive on edges"),
    B("Closing width 17 optimal (9 under-merges, 25 over-merges) · rect &gt; ellipse · blur 5 best"),
    B("Scored ranking: F1 0.320 → 0.399; ranking failures on dev 58 → 33 images"),
    B("New dev-only test: pooled 9×3/17×5/25×7 scales regressed validation F1 0.341 → 0.310 and ran ~2× slower; original C retained"),
)

# 8 results (Youssef)
story += slide(
    P("7 · Results: development vs held-out test", h1),
    P("Speaker: Youssef (~1 min)", speaker),
    Image(str(FIG / "report_chart_f1.png"), width=7.2 * inch,
          height=7.2 * inch * 0.4, kind="proportional"),
    B("Final pipeline: dev F1 <b>0.399</b> → test F1 <b>0.310</b> (baselines ≈0.08–0.10) — honest generalisation gap"),
)

# 9 failures (Bassent)
story += slide(
    P("8 · Failure analysis (test set)", h1),
    P("Speaker: Bassent (~1 min)", speaker),
    B("Correct 42 · weak-overlap 31 · wrong-blob 25 · ranking 20 · partial 12 (of 130)"),
    B("Dominant mode: <b>fixed 17×5 SE deforms small/angled plates</b> (segmentation/morphology stage)"),
    B("Live failure example ready: Cars367.png / Cars211.png stage panels"),
    B("Fixes queued (dev protocol): multi-scale closing; conditional median for impulse noise (tested: S&amp;P F1 0.01→0.30)"),
)

# 10 demo (driver: Bassent, narrator: Youssef)
story += slide(
    P("9 · Live demo", h1),
    P("Driver: Bassent · Narrator: Youssef (~1.5 min incl. unseen image + failure case)", speaker),
    B("Gradio app (<i>app/</i>) and CLI both call the same <i>detect_single_image()</i>"),
    B("Upload → annotated box + stage gallery (smoothed / edges / binary / refined) + timing"),
    B("Next: unseen image live, then a known failure case (salt-and-pepper / small plate)"),
    B("Backup: <i>python -m src.run_pipeline --image … --stages-dir …</i>"),
)

# 11 limitations (Nader/Kerillos)
story += slide(
    P("10 · Limitations &amp; future work", h1),
    P("Speakers: Nader &amp; Kerillos (~0.5 min)", speaker),
    B("Not scale-invariant (fixed-pixel SE) · top-1 misses multi-plate images (ceiling 0.92 recall)"),
    B("Impulse noise needs the conditional median gate · angled plates vs axis-aligned SEs"),
    B("Ethics: public CC0 photos, plate localisation only (no OCR/identification), course prototype"),
    B("Future: multi-scale morphology, score-threshold instead of strict top-1, second-dataset check"),
)

# 12 contributions / close (all)
story += slide(
    P("11 · Contributions &amp; questions", h1),
    P("All members (~0.5 min)", speaker),
    B("Youssef — Tech Lead, integration, pipeline/config, ranking · Kerillos — data/baselines/degradation"),
    B("Nader — enhancement/restoration/frequency · Bassent — segmentation/morphology/evaluation/demo"),
    B("Reproduce everything: <i>pip install -r requirements.txt</i> → README commands; tests + CI in repo"),
    B("AI assistance declared in the report; all numbers trace to committed logs/CSVs"),
)

doc = SimpleDocTemplate(
    str(ROOT / "report" / "slides.pdf"), pagesize=PAGE,
    leftMargin=0.55 * inch, rightMargin=0.55 * inch,
    topMargin=0.4 * inch, bottomMargin=0.4 * inch,
    title="CSE281 Car License Plate Detection - Presentation",
    author="Youssef George, Kerillos Younan, Nader Elsayed, Bassent Ekramy")
doc.build(story)
print("wrote", ROOT / "report" / "slides.pdf")
