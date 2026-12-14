"""Check a TikZ figure or the complete atlas for drawing collisions."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations
from math import ceil, floor
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import fitz
from PIL import Image, ImageChops, ImageDraw, ImageFilter

# Internal superscripts and arrows on their own ports need sub-point tolerance.
SCALE = 5
MIN_INK = 6
WIRE_MESHES = {"02-dense-layers", "07-receptive-fields", "08-convolution-1d"}


@dataclass
class Mark:
    bounds: tuple
    ink: Image.Image
    kind: str
    sequence: int
    description: str = ""


def overlap(first, second, min_pixels=MIN_INK):
    """Return the bounds of significant shared ink in PDF coordinates."""
    ax, ay, az, aw = first.bounds
    bx, by, bz, bw = second.bounds
    x, y, z, w = max(ax, bx), max(ay, by), min(az, bz), min(aw, bw)
    if x >= z or y >= w:
        return None
    shared = ImageChops.multiply(
        first.ink.crop((x - ax, y - ay, z - ax, w - ay)),
        second.ink.crop((x - bx, y - by, z - bx, w - by)),
    )
    ink_box = shared.getbbox()
    if ink_box and shared.histogram()[255] >= min_pixels:
        return fitz.Rect(
            (x + ink_box[0]) / SCALE, (y + ink_box[1]) / SCALE,
            (x + ink_box[2]) / SCALE, (y + ink_box[3]) / SCALE,
        )
    return None


def subpaths(drawing):
    """Flatten cubic curves and keep separate PDF subpaths separate."""
    path = []
    for item in drawing["items"]:
        command = item[0]
        if command == "re":
            rect = item[1]
            points = [rect.tl, rect.tr, rect.br, rect.bl, rect.tl]
        elif command == "qu":
            quad = item[1]
            points = [quad.ul, quad.ur, quad.lr, quad.ll, quad.ul]
        elif command == "l":
            points = item[1:]
        elif command == "c":
            a, b, c, d = item[1:]
            points = [a]
            for step in range(1, 21):
                t = step / 20
                u = 1 - t
                points.append(a * u**3 + b * (3*u*u*t) + c * (3*u*t*t) + d * t**3)
        else:
            continue
        if path and abs(path[-1] - points[0]) < 0.02:
            path.extend(points[1:])
        else:
            if path:
                yield path
            path = list(points)
    if path:
        yield path


def drawing_marks(drawing):
    """Return stroke and solid masks for a visible vector object."""
    bounds = drawing["rect"]
    width = drawing.get("width") or 0
    # LaTeX's fraction bars and other internal math rules are glyph furniture.
    if drawing["type"] == "s" and len(drawing["items"]) == 1 and width < 0.46:
        if drawing["items"][0][0] == "l":
            return None, None
    pad = width + 1
    x, y = floor((bounds.x0 - pad)*SCALE), floor((bounds.y0 - pad)*SCALE)
    z, w = ceil((bounds.x1 + pad)*SCALE), ceil((bounds.y1 + pad)*SCALE)
    if (z - x) * (w - y) > 25_000_000:
        raise ValueError("Check one tightly cropped figure per PDF page.")
    outline = Image.new("L", (z-x, w-y))
    area = Image.new("L", outline.size)
    pen, brush = ImageDraw.Draw(outline), ImageDraw.Draw(area)
    runs = list(subpaths(drawing))
    is_closed = all(
        len(path) > 2 and (abs(path[0] - path[-1]) < .1 or drawing["closePath"])
        for path in runs
    )
    is_filled = drawing.get("fill") is not None
    is_junction = (
        is_filled and bounds.width < 4 and bounds.height < 4
        and len(runs) == 1 and all(item[0] == "c" for item in drawing["items"])
    )
    is_arrowhead = is_filled and (
        drawing.get("color") == drawing.get("fill") or drawing["type"] == "f"
    ) and max(bounds.width, bounds.height) < 13 and not is_junction
    if is_junction:
        kind = "junction"
    elif is_arrowhead:
        kind = "arrowhead"
    elif is_filled or is_closed:
        kind = "shape"
    else:
        kind = "wire"
    for run in runs:
        pixels = [(round(point.x*SCALE)-x, round(point.y*SCALE)-y) for point in run]
        if width:
            if (is_closed or is_filled) and pixels[0] != pixels[-1]:
                pixels.append(pixels[0])
            pen.line(pixels, fill=255, width=max(1, round(width*SCALE)), joint="curve")
        if is_filled:
            brush.polygon(pixels, fill=255)
    if kind in {"arrowhead", "junction"}:
        outline = ImageChops.lighter(outline, area)
    sequence = drawing["seqno"]
    stroke = Mark((x,y,z,w), outline, kind, sequence) if outline.getbbox() else None
    interior = area.filter(ImageFilter.MinFilter(2*ceil(.85*SCALE) + 1))
    solid = Mark((x,y,z,w), interior, kind, sequence) if interior.getbbox() and kind == "shape" else None
    return stroke, solid


def text_marks(page):
    """Render glyph ink without drawings, then isolate each PDF text operation."""
    spans = {}
    for span in page.get_texttrace():
        spans.setdefault(span["seqno"], []).append(span)
    if not spans:
        return []
    with fitz.open() as text:
        text.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        p = text[0]
        p.add_redact_annot(p.rect, fill=False, cross_out=False)
        p.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_NONE,
            graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
            text=fitz.PDF_REDACT_TEXT_NONE,
        )
        pix = p.get_pixmap(matrix=fitz.Matrix(SCALE,SCALE), colorspace=fitz.csGRAY)
        glyphs = Image.frombytes("L", (pix.width,pix.height), pix.samples).point(
            lambda value: 255 if value < 180 else 0
        )
    for sequence, runs in spans.items():
        bounds = fitz.Rect(runs[0]["bbox"])
        for run in runs[1:]:
            bounds |= fitz.Rect(run["bbox"])
        x, y = max(0,floor(bounds.x0*SCALE)), max(0,floor(bounds.y0*SCALE))
        z, w = min(glyphs.width,ceil(bounds.x1*SCALE)), min(glyphs.height,ceil(bounds.y1*SCALE))
        if x < z and y < w:
            characters = [glyph for run in runs for glyph in run["chars"]]
            letter_boxes = Image.new("L", (z-x, w-y))
            pen = ImageDraw.Draw(letter_boxes)
            for code, _, _, (left, top, right, bottom) in characters:
                if not chr(code).isspace():
                    pen.rectangle(
                        (floor(left*SCALE)-x, floor(top*SCALE)-y,
                         ceil(right*SCALE)-x, ceil(bottom*SCALE)-y),
                        fill=255,
                    )
            ink = ImageChops.multiply(glyphs.crop((x,y,z,w)), letter_boxes)
            description = "".join(chr(glyph[0]) for glyph in characters)
            yield Mark((x,y,z,w), ink, "label", sequence, description)


def collisions(page, name):
    strokes, solids = [], []
    for drawing in page.get_drawings():
        stroke, solid = drawing_marks(drawing)
        if stroke:
            strokes.append(stroke)
        if solid:
            solids.append(solid)
    labels = list(text_marks(page))
    junctions = [s for s in strokes if s.kind == "junction"]

    def on_junction(bounds):
        # Only short contacts at a visible junction can connect two stroke paths.
        if max(bounds.width,bounds.height) > 4:
            return False
        center = (bounds.tl + bounds.br) / 2
        return any(fitz.Rect(*(v/SCALE for v in s.bounds)).contains(center) for s in junctions)

    for a, b in combinations(solids, 2):
        hit = overlap(a, b)
        if hit:
            yield "shape/shape", a, b, hit
    for label in labels:
        for stroke in strokes:
            if stroke.kind != "junction":
                hit = overlap(label, stroke)
                if hit:
                    yield "label/drawing", label, stroke, hit
    for a, b in combinations(labels, 2):
        hit = overlap(a, b)
        if hit:
            yield "label/label", a, b, hit
    for stroke in strokes:
        if stroke.kind not in {"wire", "arrowhead", "junction"}:
            continue
        for solid in solids:
            hit = overlap(stroke, solid)
            if hit:
                yield "connector/shape", stroke, solid, hit
    if name not in WIRE_MESHES:
        connectors = [s for s in strokes if s.kind in {"wire", "arrowhead"}]
        for a, b in combinations(connectors, 2):
            if a.kind == "wire" and b.kind == "arrowhead" and b.sequence == a.sequence + 1:
                continue  # PDF emits the arrow tip directly after its shaft.
            hit = overlap(a, b, min_pixels=4)
            if hit and not on_junction(hit):
                yield "wire/wire", a, b, hit


def make_pdf(root, scratch, latex):
    figures = sorted((root/"figures").glob("*.tex"))
    tex = scratch/"layout-check.tex"
    tex.write_text(
        r"\documentclass[11pt,multi=tikzpicture,border=8pt]{standalone}" "\n"
        r"\usepackage{amsmath,nn-diagrams}" "\n"
        r"\begin{document}" "\n"
        + "\n".join(r"\input{figures/"+f.name+"}" for f in figures) + "\n"
        r"\end{document}" "\n"
    )
    result = run(
        [latex, "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={scratch}", str(tex)],
        cwd=root, capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-4000:] + result.stderr[-1000:])
    return tex.with_suffix(".pdf"), [f.stem for f in figures]


def inspect(pdf, names=None):
    failures = 0
    with fitz.open(pdf) as doc:
        if names and len(doc) != len(names):
            raise ValueError("Expected one standalone PDF page per figure.")
        for page in doc:
            name = names[page.number] if names else f"{pdf.stem} page {page.number + 1}"
            for category, a, b, bounds in collisions(page, name):
                failures += 1
                x, y = (bounds.tl+bounds.br)/2
                left = a.description or f"{a.kind} #{a.sequence}"
                right = b.description or f"{b.kind} #{b.sequence}"
                print(f"{name} | {category} | {left} / {right} | ({x:.1f}, {y:.1f}) pt")
        print(f"{len(doc)} pages checked. {failures} potential collisions.")
    return int(failures > 0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?", help="check an existing standalone PDF")
    parser.add_argument("--latex", default="pdflatex", help="LaTeX compiler path")
    args = parser.parse_args()
    if args.pdf:
        return inspect(args.pdf)
    with TemporaryDirectory(prefix="nn-layout-") as directory:
        root = Path(__file__).resolve().parents[1]
        pdf, names = make_pdf(root, Path(directory), args.latex)
        return inspect(pdf,names)


if __name__ == "__main__":
    raise SystemExit(main())
