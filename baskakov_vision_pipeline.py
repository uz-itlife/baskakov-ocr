"""Baskakov dictionary Vision pipeline.

Sends page PNG images directly to Gemini Vision — no Tesseract OCR.
Correctly recognises all three U-variants У / Ў / Ү that Tesseract confuses.

Pages already rendered to out/pages/ by baskakov_pipeline.py.
Outputs JSON batches to out/batches_vision/, merged by merge_batches.py.
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("baskakov_vision")

ROOT = Path(__file__).parent
PAGES_DIR = ROOT / "out" / "pages"
BATCHES_DIR = ROOT / "out" / "batches_vision"

GEMINI_MODEL = "gemini-3.1-flash-lite"
PAGES_PER_BATCH = 2   # 445 batches total — fits within 500 RPD free-tier quota

PROMPT = """\
Ты обрабатываешь ИЗОБРАЖЕНИЯ страниц каракалпакско-русского словаря Баскакова (1958).
Страницы {first}–{last}. Двухколоночный формат: каракалпакское слово жирным + русский перевод.

━━━ ТРИ РАЗНЫЕ БУКВЫ «У» — различай их точно ━━━
  • У  (обычная)  — как в русском «улица», без надстрочных знаков
  • Ў  (краткая)  — У с дужкой (˘) сверху; в каракалпакском часто в конце слов:
                    жалаў, алаў, суў, таў, қамаў, тезеклеў
  • Ү  (хвостатая) — У с хвостом вниз; каракалпакская буква:
                    үн (звук), үй (дом), үлгі (образец)

━━━ Другие каракалпакские буквы — сохраняй точно ━━━
  Ң ң   Қ қ   Ғ ғ   Ә ә   Ө ө

━━━ OCR-артефакты в РУССКИХ переводах — исправляй ━━━
  • «б» вместо «о»  (раббтать→работать, хорбший→хороший)
  • «й» вместо «и»  (жйзнь→жизнь, зажйточный→зажиточный)
  • «ё» вместо «е»  (прёданный→преданный, врёмя→время)
  • «ӛ» вместо «э»  (ӛтот→этот, ӛкономика→экономика)

━━━ Правила ━━━
  1. Каждая словарная статья → один объект {{"headword": "...", "translation": "..."}}.
  2. Переносы строк внутри слов (ра-\\nботать) объединяй в одно слово.
  3. НЕ включай колонтитулы, номера страниц, буквенные разделители (А, Б, В…).
  4. Верни ТОЛЬКО JSON-массив объектов, без markdown и пояснений.\
"""


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.ClientError):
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


def parse_pages_vision(client: genai.Client,
                        image_paths: list[Path],
                        page_range: tuple[int, int]) -> list[dict]:
    """Send page images to Gemini Vision and return parsed dictionary entries."""
    parts: list = []
    for img_path in image_paths:
        parts.append(types.Part.from_bytes(
            data=img_path.read_bytes(),
            mime_type="image/png",
        ))
    parts.append(types.Part.from_text(
        text=PROMPT.format(first=page_range[0], last=page_range[1])
    ))

    response = _generate_with_retry(
        client,
        model=GEMINI_MODEL,
        contents=parts,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw = response.text
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        log.warning("Non-JSON response for pages %s-%s, saving raw", *page_range)
        return [{"_raw": raw}]


def run_vision_batches(image_paths: list[Path],
                        pages_per_batch: int = PAGES_PER_BATCH) -> None:
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client()

    for i in range(0, len(image_paths), pages_per_batch):
        chunk = image_paths[i:i + pages_per_batch]
        page_nums = [int(p.stem.split("_")[1]) for p in chunk]
        page_range = (page_nums[0], page_nums[-1])
        out_path = BATCHES_DIR / f"batch_{page_range[0]:04d}_{page_range[1]:04d}.json"
        if out_path.exists():
            log.info("Skip (cached): pages %d-%d", *page_range)
            continue

        entries = parse_pages_vision(client, chunk, page_range)
        out_path.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log.info("Vision-parsed pages %d-%d -> %d entries", *page_range, len(entries))
        time.sleep(4)  # 15 RPM free-tier limit


def main() -> None:
    parser = argparse.ArgumentParser(description="Baskakov Vision pipeline")
    parser.add_argument("--start", type=int, default=None, help="first page (1-based)")
    parser.add_argument("--end",   type=int, default=None, help="last page (inclusive)")
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY not set (use .env or $env:GEMINI_API_KEY)")

    image_paths = sorted(PAGES_DIR.glob("page_*.png"))
    if args.start:
        image_paths = [p for p in image_paths
                       if int(p.stem.split("_")[1]) >= args.start]
    if args.end:
        image_paths = [p for p in image_paths
                       if int(p.stem.split("_")[1]) <= args.end]

    if not image_paths:
        raise SystemExit(f"No page images found in {PAGES_DIR}")

    log.info("Vision pipeline: %d pages -> %d batches",
             len(image_paths), -(-len(image_paths) // PAGES_PER_BATCH))
    run_vision_batches(image_paths)


if __name__ == "__main__":
    main()
