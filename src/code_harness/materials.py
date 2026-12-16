"""PDF preparation with explicit page maps; never infer semantic alignment."""
import hashlib
from pathlib import Path
import shutil
import subprocess
from .data import asset_path, packets, load, save


def pdf_pages(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are unsupported")
    return len(reader.pages)


def render_pages(pdf, pages, output):
    binary = shutil.which("pdftoppm")
    if not binary:
        raise RuntimeError("Install Poppler: pdftoppm is required")
    total = pdf_pages(pdf)
    if not pages or any(type(x) is not int or not 1 <= x <= total for x in pages):
        raise ValueError("Explicit PDF pages must be nonempty and in range (1-based)")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = []
    for page in sorted(set(pages)):
        prefix = output / ("page_%03d" % page)
        subprocess.run([binary, "-f", str(page), "-l", str(page), "-scale-to", "2000", "-singlefile",
                        "-png", str(pdf), str(prefix)], check=True, timeout=90,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        image = prefix.with_suffix(".png")
        if not image.is_file() or image.stat().st_size == 0:
            raise RuntimeError("PDF page render produced no image")
        result.append(image)
    return result


def prepare(dataset, materials, output):
    """Output solver-only tree and private grader tree. Original PDFs are unchanged."""
    batches, mapping = packets(dataset), load(materials)
    root = Path(materials).resolve().parent
    question_pdf = asset_path(root, mapping["question_pdf"])
    rubric_pdf = asset_path(root, mapping["rubric_pdf"])
    from pypdf import PdfReader
    question_reader, rubric_reader = PdfReader(question_pdf), PdfReader(rubric_pdf)
    maps = mapping["batches"]
    if len(maps) != len(batches) or {str(b["group"]) for b in maps} != {b["group"] for b in batches}:
        raise ValueError("Page map must cover each dataset group exactly once")
    by_group = {str(b["group"]): b for b in maps}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    solver = output / "solver"
    solver.mkdir()
    grader = output / "private_grading"
    grader.mkdir()
    tasks, grade_batches = [], []
    for index, batch in enumerate(batches, 1):
        spec = by_group[batch["group"]]
        qp = sorted(set(mapping.get("shared_question_pages", []) + spec["question_pages"]))
        rp = sorted(set(mapping.get("shared_rubric_pages", []) + spec["rubric_pages"]))
        qimages = render_pages(question_pdf, qp, solver / ("batch_%03d" % index))
        rimages = render_pages(rubric_pdf, rp, grader / ("batch_%03d" % index))
        for task in batch["tasks"]:
            # Page map is authoritative; all supplied question images are replaced by mapped PDF pages.
            tasks.append({"id": task["id"], "group": batch["group"], "context": task["context"],
                          "question": task["question"],
                          "question_images": [str(p.relative_to(solver)).replace("\\", "/") for p in qimages]})
        grade_batches.append({"group": batch["group"], "part_ids": [t["id"] for t in batch["tasks"]],
                              "question_pages": qp, "rubric_pages": rp,
                              "question_text": batch["shared_context"] + "\n" + "\n".join(
                                  t["id"] + "\n" + t["context"] + "\n" + t["question"] for t in batch["tasks"]),
                              "pdf_question_text": "\n".join(question_reader.pages[p-1].extract_text() or "" for p in qp),
                              "rubric_text": "\n".join(rubric_reader.pages[p-1].extract_text() or "" for p in rp),
                              "question_images": [str(p.relative_to(output)).replace("\\", "/") for p in qimages],
                              "rubric_images": [str(p.relative_to(output)).replace("\\", "/") for p in rimages]})
    save(solver / "questions.json", {"schema_version": 1, "exam_id": batches[0]["exam_id"],
         "shared_context": batches[0]["shared_context"], "tasks": tasks})
    save(output / "grading_batches.json", {"schema_version": 1, "exam_id": batches[0]["exam_id"],
         "transport": "pdf_pages_as_images", "question_pdf_sha256": hashlib.sha256(question_pdf.read_bytes()).hexdigest(),
         "rubric_pdf_sha256": hashlib.sha256(rubric_pdf.read_bytes()).hexdigest(), "batches": grade_batches})


def export_answers(answers, output):
    """Produce a complete submission PDF for the original whole-PDF scorer."""
    import reportlab
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted
    from xml.sax.saxutils import escape
    data = load(answers)
    if data.get("status") != "completed" or data.get("demo") or not data.get("answers"):
        raise ValueError("Only completed non-demo submissions can be exported")
    output = Path(output)
    if output.exists():
        raise ValueError("Refusing to overwrite a PDF")
    output.parent.mkdir(parents=True, exist_ok=True)
    font = Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"
    pdfmetrics.registerFont(TTFont("HarnessMono", str(font)))
    # Bundled Vera supports Latin/Greek/Cyrillic, not CJK. Refuse missing glyphs rather than silently corrupt.
    supported = pdfmetrics.getFont("HarnessMono").face.charToGlyph
    full = "".join(data["answers"].values()) + data.get("exam_id", "")
    if any(ord(c) not in supported for c in full if not c.isspace()):
        raise ValueError("Submission contains unsupported PDF glyphs; use image scoring or an external Unicode PDF exporter")
    style = ParagraphStyle("answer", fontName="HarnessMono", fontSize=9, leading=12)
    story = [Paragraph(escape(data.get("exam_id", "Exam")), style), Spacer(1, 12)]
    for identity, answer in data["answers"].items():
        story.extend([Paragraph(escape(identity), style), Spacer(1, 5),
                      Preformatted(answer.replace("\t", "    "), style, maxLineLength=86), Spacer(1, 14)])
    SimpleDocTemplate(str(output)).build(story)


def bundle(question_pdf, rubric_pdf, output):
    from pypdf import PdfWriter
    output = Path(output)
    if output.exists():
        raise ValueError("Refusing to overwrite a PDF")
    writer = PdfWriter()
    writer.append(str(question_pdf))
    writer.append(str(rubric_pdf))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        writer.write(stream)
