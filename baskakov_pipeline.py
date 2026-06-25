"""Baskakov dictionary OCR pipeline.

PDF (890 scanned pages, 2 columns) -> page images -> tesseract OCR
-> batches of raw text -> Gemini API splits into dictionary entries
-> JSON batches in out/batches/, later merged by merge_batches.py.

ponytail: split_into_entries() is a placeholder, and OCR text still
carries stress-accent diacritics (printed as "е́" etc., which tesseract
often misreads as a different letter entirely, e.g. "ё" or "б") uncorrected.
Karakalpak-only letters are handled via the local tessdata/ models (kaz+bel
cover Ә/Ғ/Қ/Ң/Ө/Ў); the accent-driven misreads are left for the Gemini
parsing step, which has the dictionary-word context a blind regex doesn't,
once the parser spec lands.
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pytesseract
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from PIL import Image
from pdf2image import convert_from_path, pdfinfo_from_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("baskakov")

ROOT = Path(__file__).parent
PDF_PATH = ROOT / "pdfs" / "baskakov.pdf"
PAGES_DIR = ROOT / "out" / "pages"
OCR_DIR = ROOT / "out" / "ocr"
BATCHES_DIR = ROOT / "out" / "batches"
TESSDATA_DIR = ROOT / "tessdata"

# rus: base Cyrillic text. kaz: covers Ә/Ғ/Қ/Ң/Ө (same glyphs as Karakalpak).
# bel: covers Ў. Together they span the Karakalpak alphabet rus.traineddata lacks.
# Set via env var, not --tessdata-dir: pytesseract splits its config string on
# whitespace, which breaks a tessdata path containing spaces (as this repo's does).
OCR_LANG = "rus+kaz+bel"
os.environ["TESSDATA_PREFIX"] = str(TESSDATA_DIR)

GEMINI_MODEL = "gemini-3.1-flash-lite"  # free tier: 500 RPD, highest daily quota of the flash models
PAGES_PER_BATCH = 5  # ponytail: arbitrary default, tune once parser spec lands
BATCH_OVERLAP = 1   # pages shared between consecutive batches to catch cross-boundary entries


def render_pages(pdf_path: Path, out_dir: Path, dpi: int = 300,
                  start: int | None = None, end: int | None = None) -> list[Path]:
    """Render PDF pages to PNG files one page at a time, skipping pages already rendered.

    ponytail: one poppler call per page, not one call for the whole range -
    rendering all 890 pages at once would hold them all in memory simultaneously.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    first = start or 1
    last = end or pdfinfo_from_path(str(pdf_path))["Pages"]
    paths = []
    for page_num in range(first, last + 1):
        out_path = out_dir / f"page_{page_num:04d}.png"
        if not out_path.exists():
            img = convert_from_path(str(pdf_path), dpi=dpi,
                                     first_page=page_num, last_page=page_num)[0]
            img.save(out_path)
        paths.append(out_path)
    return paths


GUTTER_SEARCH_BAND = (0.35, 0.65)  # fraction of page width to search for a column gutter
GUTTER_RATIO_THRESHOLD = 0.1  # gutter trough must be this much emptier than the band's busiest column


def find_column_gutter(gray: np.ndarray) -> int | None:
    """Locate the x-coordinate of a two-column gutter, or None for a single-column page."""
    width = gray.shape[1]
    dark = (gray < 180).sum(axis=0)  # ink density per column
    lo, hi = int(width * GUTTER_SEARCH_BAND[0]), int(width * GUTTER_SEARCH_BAND[1])
    window = dark[lo:hi]
    gutter_x = lo + int(np.argmin(window))
    if window.max() == 0 or dark[gutter_x] / window.max() > GUTTER_RATIO_THRESHOLD:
        return None
    return gutter_x


def ocr_page(image_path: Path) -> str:
    """Run tesseract on a page image, OCR-ing left/right columns separately when found."""
    img = Image.open(image_path)
    gutter_x = find_column_gutter(np.array(img.convert("L")))
    if gutter_x is None:
        return pytesseract.image_to_string(img, lang=OCR_LANG)
    left = img.crop((0, 0, gutter_x, img.height))
    right = img.crop((gutter_x, 0, img.width, img.height))
    left_text = pytesseract.image_to_string(left, lang=OCR_LANG)
    right_text = pytesseract.image_to_string(right, lang=OCR_LANG)
    return f"{left_text}\n\n{right_text}"


def ocr_all_pages(image_paths: list[Path]) -> dict[int, str]:
    """OCR each page, caching raw text to out/ocr/page_NNNN.txt."""
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    texts: dict[int, str] = {}
    for img_path in image_paths:
        page_num = int(img_path.stem.split("_")[1])
        txt_path = OCR_DIR / f"{img_path.stem}.txt"
        if txt_path.exists():
            texts[page_num] = txt_path.read_text(encoding="utf-8")
            continue
        text = ocr_page(img_path)
        txt_path.write_text(text, encoding="utf-8")
        texts[page_num] = text
        log.info("OCR done: page %d", page_num)
    return texts


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.ClientError):
        # Daily quota exhaustion (429 RPD) — retrying won't help; fail fast.
        msg = str(exc).lower()
        return "quota" not in msg and "billing" not in msg
    return False


@retry(
    retry=retry_if_exception_type((genai_errors.ServerError, genai_errors.ClientError)),
    wait=wait_exponential(multiplier=5, min=5, max=60),
    stop=stop_after_attempt(5),
)
def _generate_with_retry(client: genai.Client, **kwargs):
    try:
        return client.models.generate_content(**kwargs)
    except (genai_errors.ServerError, genai_errors.ClientError) as e:
        if not _is_transient(e):
            raise SystemExit(f"Daily quota exhausted — resume tomorrow: {e}") from e
        raise


def split_into_entries(client: genai.Client, batch_text: str, page_range: tuple[int, int]) -> list[dict]:
    """Ask Gemini to split raw OCR text of a page batch into dictionary entries.

    ponytail: prompt/schema are placeholders — full parser spec pending.
    ponytail: retries on 503/429 (Gemini overload / rate limit), 5 attempts with
    backoff; raise the cap if the API keeps overloading at this volume.
    """
    response = _generate_with_retry(
        client,
        model=GEMINI_MODEL,
        contents=(
            "Ты обрабатываешь OCR-текст каракалпакско-русского словаря Баскакова (1958).\n"
            "Сканированные страницы содержат напечатанные знаки ударения над гласными. "
            "Tesseract читает гласную+ударение как другую букву — это OCR-артефакты "
            "в русских переводах, которые нужно исправить:\n"
            "  • «б» вместо «о» (раббтать→работать, хорбший→хороший, стбит→стоит)\n"
            "  • «й» вместо «и» (зажйточный→зажиточный, жйзнь→жизнь, пбльзуется→пользуется)\n"
            "  • «ё» вместо «е» там где слово явно неверное "
            "(прёданный→преданный, врёмя→время, крёпкий→крепкий)\n"
            "  • «ӛ» вместо «э» (ӛтот→этот, ӛтой→этой, ӛкономика→экономика)\n\n"
            "Каракалпакские заголовки (поле headword) тоже могут содержать OCR-ошибки. "
            "Исправляй их, если видишь явную ошибку, но СОХРАНЯЙ каракалпакские "
            "специальные буквы: Ң Қ Ғ Ә Ө Ў ң қ ғ ә ө ў — они правильные.\n"
            "Типичные OCR-ошибки в заголовках:\n"
            "  • строчная «и» вместо «ы» или «і» (пишется и читается похоже)\n"
            "  • «л» вместо «п» или «п» вместо «л» (схожие глифы при плохом скане)\n"
            "  • лишний или пропущенный дефис в составных словах\n"
            "  • заглавная буква в середине слова (OCR-артефакт от жирного шрифта)\n\n"
            "ВАЖНО:\n"
            "  1. Не выдумывай слов — исправляй только то, что явно неверно.\n"
            "  2. Настоящую букву «ё» в словах ещё/её/идёт/даёт/всё/моё — не трогай.\n"
            "  3. Переносы строк внутри слов (ра-\nботать) объединяй в одно слово.\n"
            "  4. Не включай в вывод колонтитулы, номера страниц и прочий не-словарный текст.\n\n"
            "Раздели текст на словарные статьи и верни JSON-массив "
            "объектов {\"headword\": ..., \"translation\": ...}.\n\n"
            f"Страницы {page_range[0]}-{page_range[1]}:\n\n{batch_text}"
        ),
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw = response.text
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        log.warning("Non-JSON response for pages %s, saving raw", page_range)
        return [{"_raw": raw}]


def run_batches(texts: dict[int, str], pages_per_batch: int = PAGES_PER_BATCH,
                overlap: int = BATCH_OVERLAP) -> None:
    """Group OCR'd pages into batches and send each to Gemini for parsing.

    Consecutive batches share `overlap` pages so entries that span a batch
    boundary aren't silently truncated. merge_batches.py deduplicates them.
    """
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client()  # reads GEMINI_API_KEY from env

    page_nums = sorted(texts)
    step = max(1, pages_per_batch - overlap)
    for i in range(0, len(page_nums), step):
        chunk = page_nums[i:i + pages_per_batch]
        page_range = (chunk[0], chunk[-1])
        out_path = BATCHES_DIR / f"batch_{page_range[0]:04d}_{page_range[1]:04d}.json"
        if out_path.exists():
            continue
        batch_text = "\n\n".join(texts[p] for p in chunk)
        entries = split_into_entries(client, batch_text, page_range)
        out_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Parsed batch pages %d-%d -> %d entries", *page_range, len(entries))
        time.sleep(4)  # ponytail: free-tier RPM=15 for gemini-3.1-flash-lite, drop/raise if tier changes


def main() -> None:
    parser = argparse.ArgumentParser(description="Baskakov dictionary OCR pipeline")
    parser.add_argument("--start", type=int, default=None, help="first page (1-based)")
    parser.add_argument("--end", type=int, default=None, help="last page (inclusive)")
    parser.add_argument("--pdf", type=Path, default=PDF_PATH)
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY not set (use .env or $env:GEMINI_API_KEY)")
    if not args.pdf.exists():
        raise SystemExit(f"PDF not found: {args.pdf}")

    image_paths = render_pages(args.pdf, PAGES_DIR, start=args.start, end=args.end)
    texts = ocr_all_pages(image_paths)
    run_batches(texts)


if __name__ == "__main__":
    main()
