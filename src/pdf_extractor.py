"""
JUSTICE-RX: PDF Text Extraction & Field Parsing
=================================================
Extracts text from uploaded PDFs (text-based and mixed),
identifies pages needing OCR, and parses court-filing fields.
"""

import base64
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

import pypdf


# ── Data classes ────────────────────────────────────────────

@dataclass
class PageResult:
    """Extraction result for a single PDF page."""
    page_number: int          # 1-based
    text: str
    has_text: bool            # True if meaningful text was extracted
    needs_ocr: bool           # True if page appears to be a scan
    char_count: int


@dataclass
class ExtractedFields:
    """Fields identified from the document text."""
    cnr: Optional[str] = None
    cnr_source: Optional[str] = None           # page + excerpt
    filing_reference: Optional[str] = None
    filing_ref_source: Optional[str] = None
    filing_date: Optional[date] = None
    filing_date_source: Optional[str] = None
    case_type: Optional[str] = None
    case_type_code: Optional[str] = None
    case_type_source: Optional[str] = None
    court_name: Optional[str] = None
    court_name_source: Optional[str] = None
    raw_dates: list = field(default_factory=list)  # all dates found


# ── Constants ───────────────────────────────────────────────

MAX_FILE_SIZE_MB = 20
MAX_PAGES = 200
MIN_TEXT_CHARS = 30  # below this, page likely needs OCR

# CNR pattern: state/dist/court-type-number-year  (e.g. DLND01-012345-2024)
CNR_PATTERN = re.compile(
    r'\b([A-Z]{2}[A-Z0-9]{2}\d{2}[-\s]?\d{5,7}[-\s]?\d{4})\b', re.IGNORECASE
)

# Filing/case number patterns
FILING_NUM_PATTERNS = [
    re.compile(r'(?:case\s*no|filing\s*no|case\s*number|suit\s*no|cr?\.\s*no)[.:]*\s*([A-Z0-9/\-]+(?:\s*of\s*\d{4})?)', re.IGNORECASE),
    re.compile(r'(?:petition\s*no|appeal\s*no|complaint\s*no)[.:]*\s*([A-Z0-9/\-]+(?:\s*of\s*\d{4})?)', re.IGNORECASE),
    re.compile(r'\b(\d{1,6}\s*/\s*\d{4})\b'),  # 123/2024
]

# Date patterns
DATE_PATTERNS = [
    (re.compile(r'(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})'), 'DMY'),
    (re.compile(r'(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})'), 'YMD'),
    (re.compile(r'(\d{1,2})\s*(?:st|nd|rd|th)?\s*(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s*[,.]?\s*(\d{4})', re.IGNORECASE), 'DMY_TEXT'),
]

FILING_DATE_KEYWORDS = [
    'date of filing', 'filed on', 'filing date', 'date of institution',
    'instituted on', 'registered on', 'date of registration',
]

MONTH_MAP = {
    'jan': 1, 'january': 1, 'feb': 2, 'february': 2,
    'mar': 3, 'march': 3, 'apr': 4, 'april': 4,
    'may': 5, 'jun': 6, 'june': 6, 'jul': 7, 'july': 7,
    'aug': 8, 'august': 8, 'sep': 9, 'september': 9,
    'oct': 10, 'october': 10, 'nov': 11, 'november': 11,
    'dec': 12, 'december': 12,
}

# Case-type keywords (map to common DDL type_name_s values)
CASE_TYPE_KEYWORDS = {
    'criminal': ['criminal', 'cri.', 'cr.', 'fir', 'ipc', 'crpc', 'sessions trial'],
    'civil': ['civil suit', 'c.s.', 'title suit', 'money suit'],
    'motor accident': ['motor accident', 'mact', 'motor vehicle'],
    'family': ['family', 'matrimonial', 'divorce', 'maintenance', 'custody'],
    'bail': ['bail', 'anticipatory bail'],
    'appeal': ['appeal', 'revision'],
    'writ': ['writ', 'habeas corpus'],
    'execution': ['execution', 'ep'],
    'labour': ['labour', 'labor', 'industrial dispute'],
    'consumer': ['consumer'],
    'cheque bounce': ['138 ni', 'cheque', 'negotiable instrument'],
}

# Court name keywords
COURT_KEYWORDS = re.compile(
    r'(?:court\s+of|before|in\s+the)\s+(.+?)(?:\n|$)',
    re.IGNORECASE
)


# ── Extraction functions ────────────────────────────────────

def validate_pdf(file_bytes: bytes) -> tuple[bool, str]:
    """Check if the PDF is valid and within limits."""
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File is {size_mb:.1f} MB (limit: {MAX_FILE_SIZE_MB} MB)."

    try:
        reader = pypdf.PdfReader(BytesIO(file_bytes))
    except pypdf.errors.PdfReadError:
        return False, "Invalid or corrupted PDF file."
    except Exception as e:
        return False, f"Cannot read PDF: {e}"

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            return False, "PDF is encrypted and cannot be decrypted."

    n_pages = len(reader.pages)
    if n_pages == 0:
        return False, "PDF has no pages."
    if n_pages > MAX_PAGES:
        return False, f"PDF has {n_pages} pages (limit: {MAX_PAGES})."

    return True, f"{n_pages} page(s), {size_mb:.1f} MB"


def extract_pages(file_bytes: bytes, *, use_ocr=False) -> list[PageResult]:
    """Extract text from each page. Flag pages needing OCR."""
    reader = pypdf.PdfReader(BytesIO(file_bytes))
    if reader.is_encrypted:
        reader.decrypt("")

    results = []
    ocr_enabled = None if use_ocr else False
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        text = text.strip()
        if len(text) < MIN_TEXT_CHARS and ocr_enabled is None:
            ocr_enabled = ocr_available()[0]
        if len(text) < MIN_TEXT_CHARS and ocr_enabled:
            ocr_text = _ocr_pdf_page(file_bytes, i)
            if ocr_text and len(ocr_text) > len(text):
                text = ocr_text
        char_count = len(text)
        has_text = char_count >= MIN_TEXT_CHARS
        needs_ocr = not has_text

        results.append(PageResult(
            page_number=i + 1,
            text=text,
            has_text=has_text,
            needs_ocr=needs_ocr,
            char_count=char_count,
        ))

    return results


def _parse_date(day, month, year, fmt) -> Optional[date]:
    """Safely parse date components."""
    try:
        if fmt == 'DMY':
            return date(int(year), int(month), int(day))
        elif fmt == 'YMD':
            return date(int(day), int(month), int(year))
        elif fmt == 'DMY_TEXT':
            m = MONTH_MAP.get(month.lower()[:3])
            if m:
                return date(int(year), m, int(day))
    except (ValueError, TypeError):
        pass
    return None


def _find_all_dates(text: str) -> list[tuple[date, str, int]]:
    """Find all dates in text with their context and position."""
    found = []
    for pattern, fmt in DATE_PATTERNS:
        for m in pattern.finditer(text):
            groups = m.groups()
            d = _parse_date(*groups, fmt)
            if d and date(1950, 1, 1) <= d <= date(2030, 12, 31):
                # Get surrounding context
                start = max(0, m.start() - 40)
                end = min(len(text), m.end() + 20)
                context = text[start:end].replace('\n', ' ').strip()
                found.append((d, context, m.start()))
    return found


def _identify_filing_date(dates: list[tuple[date, str, int]], full_text: str) -> Optional[tuple[date, str]]:
    """Pick the most likely filing date from candidates."""
    if not dates:
        return None

    # Look for dates near filing-date keywords
    text_lower = full_text.lower()
    for keyword in FILING_DATE_KEYWORDS:
        pos = text_lower.find(keyword)
        if pos >= 0:
            # Find the closest date after this keyword
            for d, ctx, dpos in dates:
                if abs(dpos - pos) < 200:  # within ~200 chars
                    return d, f"Near '{keyword}': {ctx}"

    # Fallback: if only one date, use it cautiously
    # If multiple, don't guess — return None
    if len(dates) == 1:
        d, ctx, _ = dates[0]
        return d, f"Only date found: {ctx}"

    return None


def extract_fields(pages: list[PageResult]) -> ExtractedFields:
    """Parse structured fields from extracted page text."""
    fields = ExtractedFields()
    full_text = "\n".join(p.text for p in pages if p.has_text)

    # ── CNR ──
    for p in pages:
        if not p.has_text:
            continue
        m = CNR_PATTERN.search(p.text)
        if m:
            fields.cnr = m.group(1).upper().replace(' ', '')
            start = max(0, m.start() - 20)
            end = min(len(p.text), m.end() + 20)
            fields.cnr_source = f"Page {p.page_number}: ...{p.text[start:end].strip()}..."
            break

    # ── Filing reference ──
    for p in pages:
        if not p.has_text:
            continue
        for pattern in FILING_NUM_PATTERNS:
            m = pattern.search(p.text)
            if m:
                fields.filing_reference = m.group(1).strip()
                start = max(0, m.start() - 20)
                end = min(len(p.text), m.end() + 20)
                fields.filing_ref_source = f"Page {p.page_number}: ...{p.text[start:end].strip()}..."
                break
        if fields.filing_reference:
            break

    # ── Dates ──
    all_dates = _find_all_dates(full_text)
    fields.raw_dates = [(d.isoformat(), ctx) for d, ctx, _ in all_dates]

    filing_result = _identify_filing_date(all_dates, full_text)
    if filing_result:
        fields.filing_date, fields.filing_date_source = filing_result

    # ── Case type ──
    text_lower = full_text.lower()
    explicit_type = re.search(r'^[ \t]*case[ \t]+type[ \t]*:[ \t]*([^\r\n]+)', full_text, re.I | re.M)
    if explicit_type:
        fields.case_type = explicit_type.group(1).strip()
        fields.case_type_source = explicit_type.group(0).strip()
    code = re.search(r'^[ \t]*case[ \t]+type[ \t]+code[ \t]*:[ \t]*(\d+(?:\.0)?)[ \t]*\r?$',
                     full_text, re.I | re.M)
    if code:
        fields.case_type_code = code.group(1).removesuffix(".0") + ".0"
    for type_key, keywords in CASE_TYPE_KEYWORDS.items():
        if fields.case_type:
            break
        for kw in keywords:
            pos = text_lower.find(kw)
            if pos >= 0:
                fields.case_type = type_key
                start = max(0, pos - 20)
                end = min(len(text_lower), pos + len(kw) + 20)
                fields.case_type_source = f"Found '{kw}': ...{full_text[start:end].strip()}..."
                break
        if fields.case_type:
            break

    # ── Court name ──
    m = COURT_KEYWORDS.search(full_text)
    if m:
        fields.court_name = m.group(1).strip()[:100]
        fields.court_name_source = f"...{m.group(0).strip()[:80]}..."

    return fields


def _run_windows_ocr(*args, payload=None):
    script = Path(__file__).with_name("windows_pdf_ocr.ps1")
    if sys.platform != "win32" or not script.is_file():
        return None
    try:
        return subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive",
             "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
            input=payload, capture_output=True, encoding="utf-8", timeout=20,
            check=True, creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _ocr_pdf_page(file_bytes, index):
    text = _ocr_with_tesseract(file_bytes, index)
    if text:
        return text
    if sys.platform == "win32":
        return _run_windows_ocr("-PageIndex", str(index),
                                payload=base64.b64encode(file_bytes).decode("ascii"))
    return None


def _ocr_with_tesseract(file_bytes, index):
    try:
        import pypdfium2

        with pypdfium2.PdfDocument(file_bytes) as document:
            page = document[index]
            try:
                bitmap = page.render(scale=min(3, 2200 / max(page.get_size())))
                try:
                    return try_ocr_page(bitmap.to_pil())
                finally:
                    bitmap.close()
            finally:
                page.close()
    except Exception:
        return None


def try_ocr_page(page_bytes_or_image) -> Optional[str]:
    """
    Attempt OCR on a page image. Returns text or None if OCR unavailable.
    Uses pytesseract if installed, otherwise returns None with explanation.
    """
    try:
        import pytesseract
        from PIL import Image

        if isinstance(page_bytes_or_image, bytes):
            img = Image.open(BytesIO(page_bytes_or_image))
        else:
            img = page_bytes_or_image

        text = pytesseract.image_to_string(img, lang='eng', timeout=10)
        return text.strip() if text.strip() else None
    except ImportError:
        return None
    except Exception:
        return None


def ocr_available() -> tuple[bool, str]:
    """Check if OCR is available on this system."""
    try:
        import pytesseract
        import pypdfium2
        pytesseract.get_tesseract_version()
        return True, "Tesseract OCR is available."
    except ImportError:
        pass
    except Exception:
        pass
    if _run_windows_ocr("-Probe") is not None:
        return True, "Windows OCR is available."
    return False, "Enable a Windows OCR language or install the Tesseract OCR dependencies."
