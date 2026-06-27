"""Merge out/batches/*.json into a single baskakov_dictionary.jsonl.

Filters junk entries and deduplicates by headword (keeps longest translation,
which resolves cross-batch-boundary duplicates in favour of the fuller entry).

Run after baskakov_pipeline.py has produced batch files.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent

# Page headers look like "752 — А" or "— 48 —" (digits + dashes, optional letter).
_PAGE_HEADER = re.compile(r"^[\d\s—–-]+[А-ЯA-Z]?[\d\s—–-]*$")


def is_junk(entry: dict) -> bool:
    """Return True for entries that are not real dictionary articles."""
    if "_raw" in entry:
        return True
    hw = str(entry.get("headword") or "").strip()
    tr = str(entry.get("translation") or "").strip()
    if not hw or not tr:
        return True
    # Pure digits (page numbers, stray numerals)
    if re.fullmatch(r"\d+", hw):
        return True
    # Page-header pattern: "752", "— 48 —", "752 — А"
    if _PAGE_HEADER.match(hw):
        return True
    # Translation is just digits/punctuation (caught stray numbers)
    if re.fullmatch(r"[\d\s.,()\-–—]+", tr):
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge batch JSON files into JSONL")
    parser.add_argument("--batches-dir", default=str(ROOT / "out" / "batches"),
                        help="directory with batch_*.json files")
    parser.add_argument("--output", default=str(ROOT / "baskakov_dictionary.jsonl"),
                        help="output .jsonl path")
    args = parser.parse_args()

    BATCHES_DIR = Path(args.batches_dir)
    OUT_PATH = Path(args.output)

    batch_files = sorted(BATCHES_DIR.glob("batch_*.json"))
    if not batch_files:
        raise SystemExit(f"No batch files found in {BATCHES_DIR}")

    # headword -> best translation (longest wins for cross-boundary duplicates)
    seen: dict[str, str] = {}
    junk_count = 0
    dup_count = 0
    raw_count = 0

    for batch_file in batch_files:
        entries = json.loads(batch_file.read_text(encoding="utf-8"))
        raw_count += len(entries)
        for entry in entries:
            if is_junk(entry):
                junk_count += 1
                continue
            hw = str(entry.get("headword") or "").strip()
            tr = str(entry.get("translation") or "").strip()
            if hw in seen:
                dup_count += 1
                if len(tr) > len(seen[hw]):
                    seen[hw] = tr  # longer translation wins
            else:
                seen[hw] = tr

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for hw, tr in seen.items():
            out.write(json.dumps({"headword": hw, "translation": tr}, ensure_ascii=False) + "\n")

    kept = len(seen)
    print(
        f"Merged {len(batch_files)} batches: "
        f"{raw_count} raw -> {junk_count} junk, {dup_count} duplicates removed "
        f"-> {kept} entries -> {OUT_PATH}"
    )


if __name__ == "__main__":
    main()
