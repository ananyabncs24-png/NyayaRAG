"""Get plain text out of an uploaded legal document.

- Digital PDFs (most court judgments): text is read directly, which is fast and exact.
- Scanned PDFs and photos (FIR copies, stamped notices): OCR with Tesseract.
  Tesseract is a separate program: sudo apt install tesseract-ocr tesseract-ocr-hin
"""

import os
import shutil

import pdfplumber
import pytesseract
from PIL import Image

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}

# A page with less text than this is probably a scan, so we OCR it instead.
MIN_CHARS_PER_PAGE = 50


class NeedsOCR(Exception):
    """Raised when a document is scanned but Tesseract isn't installed."""


def _ocr_languages():
    langs = set(pytesseract.get_languages())
    return "eng+hin" if "hin" in langs else "eng"


def _ocr(image):
    if not shutil.which("tesseract"):
        raise NeedsOCR(
            "This looks like a scanned document or photo, which needs OCR. "
            "Install Tesseract with: sudo apt install tesseract-ocr tesseract-ocr-hin"
        )
    return pytesseract.image_to_string(image, lang=_ocr_languages())


def _read_pdf(path):
    pages, ocr_pages = [], 0
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if len(text.strip()) < MIN_CHARS_PER_PAGE:
                # Render the page as an image and read it with OCR.
                image = page.to_image(resolution=300).original
                text = _ocr(image)
                ocr_pages += 1
            pages.append(text)
    return "\n\n".join(pages), len(pages), ocr_pages


def extract_text(path):
    """Return (text, note) where note says how the text was obtained."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        text, n_pages, ocr_pages = _read_pdf(path)
        if ocr_pages == 0:
            note = f"Read {n_pages} page(s) directly from the PDF."
        else:
            note = f"Read {n_pages} page(s); {ocr_pages} were scanned and read with OCR (check for errors)."
    elif ext in IMAGE_TYPES:
        text = _ocr(Image.open(path))
        note = "Read from an image with OCR (check for errors)."
    elif ext == ".txt":
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        note = "Read from a text file."
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Upload a PDF, an image or a .txt file.")

    return text.strip(), note


def shorten(text, max_chars):
    """Fit long documents into the model's context window.

    Keeps the beginning (parties, facts) and the end (decision, deadlines),
    which is where the most important information usually is.
    """
    if len(text) <= max_chars:
        return text, False
    head = int(max_chars * 0.7)
    tail = max_chars - head
    return text[:head] + "\n\n[... middle of the document skipped ...]\n\n" + text[-tail:], True
