"""Read a policy PDF into ordered blocks of exact text.

opendataloader-pdf reads the PDF. This module tidies its output: it takes headings off
the paragraphs they were joined to, groups boxes, and leaves out headers and footers.
pdfplumber only checks that no text was lost. Nothing here is specific to one policy, and
anything uncertain becomes a warning for the reviewer. Clause hierarchy, sentences that
run across pages, and corrections belong to structure.py.

Run from the project root:  python -m policy_pipeline.parse [file or folder]
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import opendataloader_pdf
import pdfplumber

from policy_pipeline.config import OUTPUT_ROOT, POLICIES_DIR, PROJECT_ROOT

OUTPUT_DIR = OUTPUT_ROOT / "parsed"
LOCAL_JAVA = PROJECT_ROOT / ".java" / "bin"  # used if present, otherwise Java from PATH

# "1.5.1.6", "13.", "a)", "(iv)", "A." or a bullet, at the start of a line.
# The text may be joined to it: "4.1The standard". An amount such as "4.5hrs" or
# "2.5 days" is not a number of this kind.
NUMBER = (r"\d{1,3}(?:\.\d{1,3})+(?![\da-z%]|\s*(?:%|(?:hours?|hrs?|days?|weeks?|months?|years?)\b))\.?"
          r"|\d{1,3}[.)](?!\d)")
LETTER = r"\(?(?:[a-zA-Z]|[ivx]{2,5}|[IVX]{2,5})\)|(?:[a-zA-Z]|[ivx]{2,5}|[IVX]{2,5})\.(?=\s)"
BULLET = r"[•➢▪◦●■□‣⁃✓·\uf000-\uf0ff]|[-–*o](?=\s)"
# "Article 5:", "SECTION 2.1 -", "Chapter IV." or "Part B" alone on its line. In "Section 5 of the
# Act" nothing sets the number apart, so that is a sentence.
NAMED = (r"(?:Article|ARTICLE|Section|SECTION|Chapter|CHAPTER|Part|PART)\s+"
         r"(?:\d{1,3}(?:\.\d{1,3})*|[IVXL]{1,6}|[A-Z])(?![\w.]*\w)")
TITLED = rf"{NAMED}(?:\s*[:.]|\s*[-–—](?=\s)|$)"
MARKER = re.compile(rf"(?:{TITLED}|{NUMBER}|{LETTER}|{BULLET})")
# "Article 5 Daily Limits": a heading if the engine found one, otherwise it is not certain.
MAYBE_TITLED = re.compile(rf"{NAMED}(?=\s+[A-Z])")

Box = tuple[float, float, float, float]  # x0, bottom, x1, top, measured from the page's bottom left


class ParseError(Exception):
    """The PDF could not be read."""


@dataclass
class Block:
    type: str  # heading, text, list_item, table, box (text in a drawn shape), diagram
    page: int
    text: str
    bbox: Box
    marker: str | None = None  # number or bullet as printed; also part of text
    rows: list[list[str]] | None = None  # tables only
    group: int | None = None  # boxes drawn together share a group
    links: list[str] = field(default_factory=list)
    room: float | None = None  # estimated space left at the end of the last line


@dataclass
class ParsedDocument:
    source: str
    pages: int
    blocks: list[Block]
    removed: list[dict]  # running headers and footers left out of the blocks
    warnings: list[dict]  # for the reviewer: page, message, and blocks if it prevents approval


@dataclass
class Piece:
    """A paragraph, heading or list item as the engine found it."""
    page: int
    lines: list[str]
    bbox: Box
    is_heading: bool
    bold: bool  # its first words, which may be only the number
    size: float


# --- the engine ------------------------------------------------------------------

def run_engine(path: Path) -> tuple[dict, str]:
    """The document as JSON, and as Markdown, the only output that has the links."""
    if LOCAL_JAVA.is_dir() and str(LOCAL_JAVA) not in os.environ["PATH"]:
        os.environ["PATH"] = f"{LOCAL_JAVA}{os.pathsep}{os.environ['PATH']}"
    if not shutil.which("java"):
        sys.exit("opendataloader-pdf needs Java 11 or later. See Setup in README.md.")
    with tempfile.TemporaryDirectory() as folder:
        try:
            opendataloader_pdf.convert(
                str(path), output_dir=folder, format=["json", "markdown"], quiet=True,
                image_output="off", keep_line_breaks=True, include_header_footer=True,
                include_links=True, table_method="cluster")
        except subprocess.CalledProcessError as error:
            raise ParseError("It may be damaged or password-protected") from error
        output = {file.suffix: file.read_text(encoding="utf-8") for file in Path(folder).iterdir()}
        return json.loads(output[".json"]), output[".md"]


def children(element: dict) -> list[dict]:
    return [child for key in ("kids", "list items", "rows", "cells") for child in element.get(key) or []]


def pieces(element: dict) -> list[Piece]:
    """All text in an element, in the engine's order."""
    found = []
    if text := (element.get("content") or "").strip():
        lines = [" ".join(line.split()) for line in text.split("\n")]
        found.append(Piece(
            element["page number"], [line for line in lines if line], tuple(element["bounding box"]),
            element["type"] == "heading", "bold" in element.get("font", "").lower(),
            element.get("font size", 0)))
    for child in children(element):
        found += pieces(child)
    return found


# --- text helpers ----------------------------------------------------------------

def text_width(text: str, size: float = 12) -> float:
    """Rough printed width. The engine gives no position for single lines or words."""
    ems = sum(0.27 if c in " iljtfr.,;:'’|!()[]" else 0.83 if c in "mwMW@%&—"
              else 0.58 if c.isupper() else 0.5 for c in text)
    return ems * size


def join_lines(lines: list[str]) -> str:
    text = lines[0]
    for line in lines[1:]:
        # "drug-" / "possession" is one word, but "pre-" / "and post-" is not.
        hyphenated = re.search(r"\w-$", text) and re.match(r"(?!(?:and|or|to)\b)[a-z]", line)
        text += ("" if hyphenated else " ") + line
    return text


def contains(outer: Box, inner: Box, slack: float = 1) -> bool:
    return (inner[0] >= outer[0] - slack and inner[1] >= outer[1] - slack
            and inner[2] <= outer[2] + slack and inner[3] <= outer[3] + slack)


def union(boxes: list[Box]) -> Box:
    x0, bottom, x1, top = zip(*boxes)
    return min(x0), min(bottom), max(x1), max(top)


def make_block(kind: str, page: int, text: str, bbox: Box, **more) -> Block:
    marker = MARKER.match(text) if kind in ("heading", "text", "list_item") else None
    if kind == "heading" and not marker:
        marker = MAYBE_TITLED.match(text)
    if marker and kind == "text":
        kind = "list_item"
    return Block(kind, page, text, tuple(round(v, 1) for v in bbox),
                 marker and marker.group(), **more)


# --- running headers and footers -------------------------------------------------

def running_text(document: dict) -> list[tuple[Box, str]]:
    """Headers and footers found by the engine that repeat on other pages."""
    found = defaultdict(list)
    for element in document["kids"]:
        if element["type"] in ("header", "footer"):
            for piece in pieces(element):
                key = re.sub(r"\d+", "#", " ".join(piece.lines))
                found[key].append((piece.page, piece.bbox))
    return [(union([box for _, box in places]), key) for key, places in found.items()
            if len({page for page, _ in places}) > 1]


def is_running(piece: Piece, running: list[tuple[Box, str]]) -> bool:
    text = re.sub(r"\d+", "#", " ".join(piece.lines))
    return any(contains(box, piece.bbox, 3) and text in key for box, key in running)


# --- body text -------------------------------------------------------------------

def rejoin_cut_words(found: list[Piece]) -> list[Piece]:
    """Beside a drawn shape the engine can cut a paragraph inside its last line and repeat
    the letter at the cut: "... of topics / a" and then "and words."."""
    kept: list[Piece] = []
    for piece in found:
        for other in found:
            end = other.lines[-1]
            if (other is not piece and len(other.lines) > 1 and len(end) <= 2
                    and piece.lines[0].startswith(end) and contains(other.bbox, piece.bbox)):
                other.lines[-1:] = piece.lines
                break
        else:
            kept.append(piece)
    return kept


def split_piece(piece: Piece, right: float) -> list[tuple[list[str], float]]:
    """Separate a heading from its text, and paragraphs from each other. A new one starts
    where a line ends early although the next word would have fitted on it.
    Returns the lines of each part, and the space left after its last line."""
    marker = MARKER.match(piece.lines[0])
    widths = [text_width(line, piece.size) for line in piece.lines]
    if marker and len(widths) > 1 and not re.match(NAMED, marker.group()):  # the lines below are usually aligned with the text, not the number
        widths[0] -= text_width(marker.group() + " ", piece.size)
    rooms = [right - piece.bbox[2] + max(widths) - width for width in widths]

    parts = [([piece.lines[0]], rooms[0])]
    for line, above, room in zip(piece.lines[1:], rooms, rooms[1:]):
        spare = above - text_width(" " + line.split()[0], piece.size)
        # The widths are estimates, so a line in lower case ("iGATE ...") needs clear proof.
        if spare > (80 if line[0].islower() else 6):
            parts.append(([line], room))
        else:
            parts[-1] = (parts[-1][0] + [line], room)
    return parts


def is_heading(piece: Piece, text: str, index: int, count: int, body_size: float) -> bool:
    """`index` is the place of this text among the `count` parts of the piece."""
    marker = MARKER.match(text)
    if len(text) > 200 or index and not marker or marker and text.endswith((".", ";", ",")):
        return False
    if index < count - 1:
        return bool(marker)
    if re.match(TITLED, text):
        return True
    # Bold alone proves little, as it may be only the number, so it counts for "4." but not "4.1".
    return (piece.is_heading or piece.size > body_size + 0.5
            or piece.bold and bool(re.match(r"\d+\.?\s", text)))


def body_blocks(piece: Piece, right: float, body_size: float, warn) -> list[Block]:
    blocks = []
    parts = split_piece(piece, right)
    for index, (lines, room) in enumerate(parts):
        for line in lines[1:]:
            if marker := re.match(rf"{NUMBER}|{TITLED}(?=\s)", line):
                warn(piece.page, f"'{marker.group()}' at the start of a line was read as part"
                                 " of the sentence before it: check it is not a clause")
        text = join_lines(lines)
        kind = "heading" if is_heading(piece, text, index, len(parts), body_size) else "text"
        if kind == "text" and MAYBE_TITLED.match(text):
            warn(piece.page, f"May be a heading, but was read as text: '{text[:60]}'")
        blocks.append(make_block(kind, piece.page, text, piece.bbox, room=round(room, 1)))
    return blocks


# --- tables ----------------------------------------------------------------------

def table_block(element: dict) -> Block:
    rows = []
    for row in element["rows"]:
        cells = [""] * element["number of columns"]
        for cell in row["cells"]:
            cells[cell["column number"] - 1] = " ".join(join_lines(p.lines) for p in pieces(cell))
        rows.append(cells)
    columns = [i for i in range(element["number of columns"]) if any(row[i] for row in rows)]
    rows = [[row[i] for i in columns] for row in rows if any(row)]
    page, bbox = element["page number"], tuple(element["bounding box"])
    if len(columns) < 2:  # a framed text, not a table
        return make_block("box", page, "\n".join(row[0] for row in rows), bbox)
    return make_block("table", page, "\n".join(" | ".join(row) for row in rows), bbox, rows=rows)


# --- text in drawn shapes --------------------------------------------------------

def box_text(found: list[Piece]) -> str:
    """The engine may cut the text of one box into pieces. Only list items get a new line."""
    items: list[list[str]] = []
    for piece in found:
        if not items or MARKER.match(piece.lines[0]):
            items.append([])
        items[-1] += piece.lines
    return "\n".join(map(join_lines, items))


def group_boxes(element: dict, loose: list[Piece], right: float, warn) -> list[Block]:
    """One group of boxes. `loose` is the text in the group that is in no box of its own."""
    page = element["page number"]
    boxes = []
    for child in element["kids"]:
        if child["type"] == "text block" and (found := pieces(child)):
            boxes.append(make_block("box", page, box_text(found), tuple(child["bounding box"])))

    labels: list[list[Piece]] = []  # pieces right under each other belong together
    for piece in sorted(loose, key=lambda p: -p.bbox[3]):
        for label in labels:
            above = label[-1].bbox
            if (-3 < above[1] - piece.bbox[3] < 0.5 * piece.size
                    and piece.bbox[0] < above[2] and above[0] < piece.bbox[2]):
                label.append(piece)
                break
        else:
            labels.append([piece])
    if not boxes and len(labels) == 1:
        parts = [part for piece in labels[0] for part, _ in split_piece(piece, right)]
        return [make_block("box", page, join_lines(part), element["bounding box"]) for part in parts]

    blocks = []
    for label in labels:
        text, bbox = box_text(label), union([p.bbox for p in label])
        below = [b for b in boxes if bbox[0] < b.bbox[2] and b.bbox[0] < bbox[2]
                 and -3 < bbox[1] - b.bbox[3] < 12]
        if len(below) == 1:  # the title of the box under it
            below[0].text = f"{text}\n{below[0].text}"
        else:
            blocks.append(make_block("box", page, text, bbox))
            if below:
                warn(page, f"'{text}' stands above {len(below)} boxes: check which words belong to which")
    if not boxes:
        if all(len(b.text) <= 40 for b in blocks):
            blocks.sort(key=lambda b: b.bbox[0])
            warn(page, "Has a diagram: check its labels and what they mean")
            return [make_block("diagram", page, "\n".join(b.text for b in blocks), element["bounding box"])]
        warn(page, "Has text on drawn shapes: check its order")
    return in_rows(blocks + boxes)


def in_rows(boxes: list[Block]) -> list[Block]:
    """Boxes from top to bottom, and from left to right in a row."""
    rows: list[list[Block]] = []
    for box in sorted(boxes, key=lambda b: -b.bbox[3]):
        if rows and box.bbox[3] > max(b.bbox[1] for b in rows[-1]) + 5:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [box for row in rows for box in sorted(row, key=lambda b: b.bbox[0])]


# --- one page --------------------------------------------------------------------

def page_elements(elements: list[dict]) -> list[dict]:
    """Text, tables and groups of boxes in the engine's order, out of the lists that hold them."""
    found = []
    for element in elements:
        if element["type"] in ("table", "text block"):
            found.append(element)
            continue
        found.append({k: v for k, v in element.items() if k not in ("kids", "list items")})
        found += page_elements(children(element))
    return found


def read_page(elements: list[dict], running: list[tuple[Box, str]], right: float,
              body_size: float, removed: list[dict], warn) -> list[Block]:
    body: list[tuple[dict, list[Piece]]] = []
    for element in page_elements(elements):
        direct = [k for k in children(element) if k["type"] != "text block"]
        own = [] if element["type"] == "table" else \
            [p for k in direct for p in pieces(k)] if element["type"] == "text block" else pieces(element)
        kept = []
        for piece in own:
            if is_running(piece, running):
                removed.append({"page": piece.page, "text": " ".join(piece.lines)})
            else:
                kept.append(piece)
        body.append((element, kept))
    whole = {id(p) for p in rejoin_cut_words([p for _, own in body for p in own])}

    blocks: list[Block] = []
    groups = []
    for element, own in body:
        own = [p for p in own if id(p) in whole]
        if element["type"] == "table":
            blocks.append(table_block(element))
        elif element["type"] == "text block":
            groups.append((element, own))
        else:
            for piece in own:
                blocks += body_blocks(piece, right, body_size, warn)

    # Text right above a table can be a row of it, so a gap is normal there.
    below = [element["type"] for element, _ in body[1:]] + [""]
    ordinary = [p for (element, own), after in zip(body, below)
                if element["type"] != "text block" and after != "table" for p in own]
    if any(map(has_wide_gap, ordinary)) or side_by_side([b for b in blocks if b.type != "table"]):
        warn(elements[0]["page number"], "Text stands in columns: check the order")
    for element, loose in groups:  # the engine can put a group after text that is below it
        boxes = group_boxes(element, loose, right, warn)
        middle = (element["bounding box"][1] + element["bounding box"][3]) / 2
        place = next((i for i, b in enumerate(blocks) if b.group is None and b.bbox[3] < middle), len(blocks))
        for box in boxes:
            box.group = element["id"]
        blocks[place:place] = boxes
    return blocks


def has_wide_gap(piece: Piece) -> bool:
    """True if the text is far too short for its width: the engine read across two columns."""
    widest = max(text_width(line, piece.size) for line in piece.lines)
    width = piece.bbox[2] - piece.bbox[0]
    # Justified text is stretched too, but only a little, and rarely in a single line.
    return width - widest > 45 and (len(piece.lines) == 1 or width > 1.3 * widest)


def side_by_side(blocks: list[Block]) -> bool:
    return any(a.bbox[2] < b.bbox[0] and min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]) > 3
               or b.bbox[2] < a.bbox[0] and min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]) > 3
               for a, b in zip(blocks, blocks[1:]))


# --- the whole document ----------------------------------------------------------

def parse_pdf(path: Path) -> ParsedDocument:
    blocks: list[Block] = []
    removed: list[dict] = []
    warnings: list[dict] = []

    def warn(page_number: int, message: str, blocks: bool = False) -> None:
        warnings.append({"page": page_number, "message": message, "blocks": blocks})

    document, markdown = run_engine(path)
    running = running_text(document)
    by_page = defaultdict(list)
    for element in document["kids"]:
        by_page[element["page number"]].append(element)
    ordinary = [p for e in document["kids"] if e["type"] not in ("table", "text block")
                for p in pieces(e)]
    right = max((p.bbox[2] for p in ordinary), default=0)  # the right margin
    sizes = Counter()
    for piece in ordinary:
        sizes[piece.size] += len("".join(piece.lines))
    body_size = sizes.most_common(1)[0][0] if sizes else 0
    for number in sorted(by_page):
        blocks += read_page(by_page[number], running, right, body_size, removed, warn)

    add_links(blocks, markdown, warn)
    for block in blocks:
        if "(cid:" in block.text or "\ufffd" in block.text:
            warn(block.page, "Has characters the PDF does not translate to text", blocks=True)
    check_text(path, blocks, running, warn)
    warnings.sort(key=lambda w: w["page"])
    return ParsedDocument(path.name, document["number of pages"], blocks, removed, warnings)


LINK = re.compile(r"\[([^\[\]]+)\]\(((?:https?|mailto):[^\s)]+)\)")


def add_links(blocks: list[Block], markdown: str, warn) -> None:
    for line in markdown.splitlines():
        for text, link in LINK.findall(line):
            whole_line = LINK.sub(r"\1", line).strip(" #-|")
            holders = ([b for b in blocks if b.text == whole_line]
                       or [b for b in blocks if text in b.text])
            if holders:
                holders[0].links.append(link)
            if len(holders) != 1:
                warn(holders[0].page if holders else 1,
                     f"Check where the link on '{text}' belongs: {link}")


def check_text(path: Path, blocks: list[Block], running: list[tuple[Box, str]], warn) -> None:
    """Compare each page with the text pdfplumber reads, leaving out headers and footers.

    Counts characters, so it finds lost or repeated text but not text in the wrong order.
    """
    ours = defaultdict(Counter)
    for block in blocks:
        text = "".join(map("".join, block.rows)) if block.rows else block.text
        ours[block.page].update("".join(text.split()))
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            theirs = Counter()
            for char in page.chars:
                middle = (char["x0"] + char["x1"]) / 2, page.height - (char["top"] + char["bottom"]) / 2
                if not any(contains(box, middle * 2) for box, _ in running):
                    theirs.update("".join(char["text"].split()))
            if not page.chars:
                warn(number, "No text could be read on this page", blocks=True)
            elif theirs.total() < 20 and page.images:
                warn(number, "Almost no text on a page with images: it may be a scan", blocks=True)
            missing, extra = theirs - ours[number], ours[number] - theirs
            if missing or extra:
                warn(number, f"Text differs from the PDF: {missing.total()} characters missing"
                             f" {''.join(missing.elements())[:40]!r}, {extra.total()} extra"
                             f" {''.join(extra.elements())[:40]!r}", blocks=True)


def parse_files(target: Path | None = None) -> Iterator[tuple[Path, ParsedDocument | None]]:
    """Each PDF in the file or folder, or named on the command line, by default all policies.
    None if it is unreadable."""
    target = target or (Path(sys.argv[1]) if len(sys.argv) > 1 else POLICIES_DIR)
    files = sorted(target.glob("*.pdf")) if target.is_dir() else [target]
    if not files or not all(f.is_file() for f in files):
        sys.exit(f"No PDF found at {target}")

    def read(file: Path) -> ParsedDocument | ParseError:
        try:
            return parse_pdf(file)
        except ParseError as error:
            return error

    with ThreadPoolExecutor(3) as pool:
        for file, result in zip(files, pool.map(read, files)):
            if isinstance(result, ParseError):
                print(f"{file.name}: could not be read. {result}")
                result = None
            yield file, result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for file, document in parse_files():
        if document is None:
            failed = True
            continue
        output = OUTPUT_DIR / f"{file.stem}.json"
        output.write_text(json.dumps(asdict(document), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{file.name}: {document.pages} pages, {len(document.blocks)} blocks")
        for warning in document.warnings:
            print(f"  page {warning['page']}: {warning['message']}")
    print(f"Saved in {OUTPUT_DIR}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
