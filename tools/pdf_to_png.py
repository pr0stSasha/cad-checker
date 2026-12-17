from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset_clean" / "dataset_clean"


def main() -> None:
    cases = sorted([p for p in DATASET.iterdir() if p.is_dir()])
    converted = 0
    skipped = 0
    for case in cases:
        pdf = case / "sheet.pdf"
        png = case / "drawing.png"
        if png.exists():
            skipped += 1
            continue
        if not pdf.exists():
            print(f"SKIP (no sheet.pdf): {case.name}")
            continue
        doc = fitz.open(pdf)
        try:
            page = doc[0]
            pix = page.get_pixmap(dpi=200)
            pix.save(png)
        finally:
            doc.close()
        converted += 1
        print(f"OK: {png.relative_to(ROOT)}")
    print(f"Done: {converted} converted, {skipped} skipped (already exist)")


if __name__ == "__main__":
    main()
