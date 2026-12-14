"""Export the selected diagram regions from the supplied lecture PDFs."""

import argparse
import csv
from pathlib import Path

import fitz


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def slide_rectangle(encoded, page):
    x0, y0, x1, y1 = map(int, encoded.split(","))
    return fitz.Rect(
        page.rect.width * x0 / 1000,
        page.rect.height * y0 / 1000,
        page.rect.width * x1 / 1000,
        page.rect.height * y1 / 1000,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slides", type=Path, help="folder containing the original PDFs")
    args = parser.parse_args()
    destination = Path(__file__).resolve().parents[1] / "source-extracts"
    decks = read_tsv(destination / "decks.tsv")
    manifest = read_tsv(destination / "manifest.tsv")

    for deck in decks:
        entries = [row for row in manifest if row["deck"] == deck["deck"]]
        if not entries:
            continue
        with fitz.open(args.slides / deck["filename"]) as source:
            for entry in entries:
                number = int(entry["page"])
                page = source[number - 1]
                clip = slide_rectangle(entry["clip_x0_y0_x1_y1"], page)
                output = destination / f"{deck['deck']}-{number:02}-{entry['slug']}.pdf"
                with fitz.open() as cropped:
                    target = cropped.new_page(width=clip.width, height=clip.height)
                    target.show_pdf_page(target.rect, source, page.number, clip=clip)
                    # Some diagram bounds cross unrelated nearby slide text.
                    if entry["mask_x0_y0_x1_y1"]:
                        mask = slide_rectangle(entry["mask_x0_y0_x1_y1"], page) & clip
                        if not mask.is_empty:
                            target.draw_rect(mask - (clip.x0, clip.y0, clip.x0, clip.y0),
                                             color=None, fill=(0, 0, 0))
                    cropped.set_metadata({
                        "title": entry["slug"].replace("-", " ").title(),
                        "subject": f"{deck['filename']}, PDF page {number}",
                    })
                    cropped.save(output, garbage=4, deflate=True)


if __name__ == "__main__":
    main()
