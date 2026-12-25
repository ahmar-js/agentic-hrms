"""Turn the parsed blocks of a policy into a tree of clauses, with its details.

The wording is never changed. Corrections come from docs/corrections.json and only
touch numbers, places in the tree, notes and which box a title belongs to. Each one is tied to the exact text it
was approved for, so it stops applying if HR changes that text.

Run from the project root:  python -m policy_pipeline.structure [file or folder]
"""
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime

from policy_pipeline.config import OUTPUT_ROOT, PROJECT_ROOT
from policy_pipeline.parse import NAMED, Block, ParsedDocument, parse_files, text_width

OUTPUT_DIR = OUTPUT_ROOT / "structured"
CORRECTIONS_FILE = PROJECT_ROOT / "docs" / "corrections.json"

DOTTED = re.compile(r"\d+(\.\d+)*\.?")
LETTERED = re.compile(r"\(?(\w+)[.)]")
TITLED = re.compile(rf"({NAMED})\W*")
# "... must include:" or "... an analysis of the following." introduces what comes next.
LEAD_IN = re.compile(r"(?i)(:\s*[-–]?|\bthe following\.?)$")
# The title row of the header table when it is drawn apart from the table under it.
TITLE_ROW = re.compile(r"(Policy(?: (?:Name|Title))?)\s*:?\s+(\S.*)")
DATE = re.compile(r"(\d{1,2})\s*(?:st|nd|rd|th)?\s*,?\s*([A-Za-z]{3,9})\.?\s*,?\s*(\d{4})")


@dataclass
class ClauseNode:
    position: int  # reading order, from 1
    parent: int | None  # position of the parent
    type: str  # section, clause, definition, paragraph, table, faq
    clause_number: str | None  # used in citations, such as "13.2(a)"
    printed_number: str | None
    text: str  # without the printed number
    page_start: int
    page_end: int
    links: list[str] = field(default_factory=list)
    flag_note: str | None = None


@dataclass
class Unfit:
    """A correction that could not be applied."""
    entry: dict
    message: str


@dataclass
class Structured:
    source: str
    policy_number: str | None
    title: str | None
    effective_from: date | None
    details: dict[str, str]  # the header table as printed
    clauses: list[ClauseNode]
    warnings: list[dict]
    unfit: list[Unfit] = field(default_factory=list)


@dataclass
class Open:
    """A clause that later blocks may still belong to."""
    node: ClauseNode
    kind: str  # heading, item (numbered or lettered), bullet, lead_in
    x0: float
    number: str | None = None  # dotted number, such as "1.5.1"
    letter: str = ""  # its letter, such as "b"
    style: tuple[str, str] = ("", "")  # how the letters of its list are printed, see `readings`
    word: str = ""  # "article" for "Article 3"


ROMAN = {"i": 1, "v": 5, "x": 10}


def readings(marker: str) -> dict[tuple[str, str], int]:
    """What a letter can stand for, by style: "(i)" is letter 9 or Roman number 1. The style is
    the kind of letter and the signs around it, so "A." and "(a)" are not in the same list."""
    letter = LETTERED.fullmatch(marker).group(1)
    signs = marker.replace(letter, "*")
    if letter.isdigit():
        return {("1", signs): int(letter)}
    case = "a" if letter.islower() else "A"
    found = {(case, signs): ord(letter.lower()) - 96} if len(letter) == 1 else {}
    if set(letter.lower()) <= set(ROMAN):
        values = [ROMAN[c] for c in letter.lower()]
        total = sum(-v if v < max(values[i:]) else v for i, v in enumerate(values))
        found["i" if case == "a" else "I", signs] = total
    return found


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- building the tree -----------------------------------------------------------

class TreeBuilder:
    def __init__(self, warn, restarts: bool = False):
        self.clauses: list[ClauseNode] = []
        self.open: list[Open] = []  # from the outermost clause to the innermost
        self.warn = warn
        self.last_number: list[int] = []
        self.restarts = restarts  # numbers start again in each article
        self.words: list[str] = []  # "part", "chapter": from the highest level to the lowest
        self.last_letter: dict[str, tuple] = {}  # signs: style and value of the last letter

    def add(self, kind: str, block: Block, text: str, parent: ClauseNode | None,
            number: str | None = None) -> ClauseNode:
        node = ClauseNode(
            len(self.clauses) + 1, parent and parent.position, kind, number,
            block.marker if number else None, text, block.page, block.page, list(block.links))
        self.clauses.append(node)
        return node

    @property
    def innermost(self) -> ClauseNode | None:
        return self.open[-1].node if self.open else None

    def close_until(self, keep) -> None:
        while self.open and not keep(self.open[-1]):
            self.open.pop()

    def heading(self, block: Block, is_title: bool) -> None:
        """A heading without a number. Nothing shows its level, so it goes at the top."""
        self.open.clear()
        self.last_letter.clear()
        node = self.add("section", block, block.text, None)
        if not is_title:
            self.open.append(Open(node, "heading", block.bbox[0]))
            self.warn(block.page, f"Heading without a number was placed at the top level:"
                                  f" '{block.text}'")

    def titled(self, block: Block) -> None:
        """Article 3, Chapter 2 and so on. A word that is new is one level under the one before."""
        name = " ".join(TITLED.fullmatch(block.marker).group(1).split())
        word, number = name.lower().split()
        if word not in self.words:
            if self.words:
                self.warn(block.page, f"{name} was placed under the {self.words[-1]} before it: check its level")
            self.words.append(word)
        above = self.words[:self.words.index(word)]
        self.close_until(lambda o: o.word in above)
        self.last_letter.clear()
        if self.restarts:
            self.last_number = []
        self.item(block, name, number)
        self.open[-1].word = word

    def numbered(self, block: Block) -> None:
        number = block.marker.rstrip(".")
        self.close_until(lambda o: o.word or o.number and number.startswith(o.number + "."))
        self.last_letter.clear()
        inside = self.open and number.startswith(self.open[-1].number + ".")
        if not inside and "." in number:
            self.warn(block.page, f"{number} has no parent clause")
        parts = [int(part) for part in number.split(".")]
        if parts < self.last_number:
            self.warn(block.page, f"{number} is out of sequence: check it is a clause number")
        self.last_number = parts
        article = next((o for o in reversed(self.open) if o.word), None)
        if self.restarts and article and not number.startswith(article.number + "."):
            self.item(block, f"{article.node.clause_number}({number})", number)
        else:
            self.item(block, number, number)

    def lettered(self, block: Block) -> None:
        """The next letter of an open list is beside the one before it. Any other style, or a first
        letter, starts a list under the innermost clause."""
        letter, found = LETTERED.fullmatch(block.marker).group(1), readings(block.marker)
        signs = block.marker.replace(letter, "*")
        lists = [o for o in reversed(self.open) if o.letter and o.style in found]

        def value(o: Open) -> int:
            return readings(o.node.printed_number)[o.style]

        first = 1 in found.values()
        before = next((o for o in lists if found[o.style] == value(o) + 1), None)
        last_style, last_value = self.last_letter.get(signs, (None, 0))
        if before:
            style = before.style
        elif found.get(last_style) == last_value + 1:  # its list was closed by a paragraph
            style = last_style
        elif first:
            style = next(s for s, v in found.items() if v == 1)
        else:
            before = lists[0] if lists else None
            style = before.style if before else next(iter(found))
            if not before and any(o.letter for o in self.open):
                self.warn(block.page, f"{block.marker} does not follow the list before it: check its level")
        if before:
            self.close_until(lambda o: o is before)
            self.open.pop()
            if abs(block.bbox[0] - before.x0) > 15:
                self.warn(block.page, f"{block.marker} follows {before.node.printed_number} but is not aligned"
                                      " with it: check its level")
        else:
            self.close_until(lambda o: o.kind != "bullet")
            parent = self.open[-1] if self.open else None
            if parent and parent.letter and block.bbox[0] < parent.x0 + 5:
                self.warn(block.page, f"{block.marker} was placed under {parent.node.printed_number} but is not"
                                      " indented: check its level")
        above = next((o.node.clause_number for o in reversed(self.open) if o.node.clause_number), None)
        self.item(block, f"{above}({letter})" if above else block.marker, None)
        self.open[-1].letter, self.open[-1].style = letter, style
        self.last_letter[signs] = style, found[style]

    def item(self, block: Block, clause_number: str, number: str | None) -> None:
        parent = self.innermost
        if block.type == "heading":
            kind = "section"
        elif parent and parent.type == "section" and re.search(r"(?i)\bdefinitions?\b", parent.text):
            kind = "definition"
        else:
            kind = "clause"
        text = block.text[len(block.marker):].strip()
        node = self.add(kind, block, text, parent, clause_number)
        self.open.append(Open(node, "heading" if block.type == "heading" else "item",
                              block.bbox[0], number))

    def bullet(self, block: Block) -> None:
        x0 = block.bbox[0]
        if any(o.kind == "bullet" and x0 < o.x0 + 10 for o in self.open):
            self.close_until(lambda o: o.kind == "bullet" and x0 < o.x0 + 10)
            while self.open and self.open[-1].kind == "bullet" and x0 < self.open[-1].x0 + 10:
                self.open.pop()
        node = self.add("paragraph", block, block.text, self.innermost)
        self.open.append(Open(node, "bullet", x0))

    def paragraph(self, block: Block) -> None:
        # Text belongs to a list item only if it is aligned with the text of that item.
        self.close_until(lambda o: o.kind == "heading" or o.word
                         or o.kind in ("item", "bullet") and block.bbox[0] > o.x0 + 5)
        node = self.add("paragraph", block, block.text, self.innermost)
        if LEAD_IN.search(block.text):
            self.open.append(Open(node, "lead_in", block.bbox[0]))

    def continuation(self, block: Block) -> None:
        last = self.clauses[-1]
        joined = re.search(r"\w-$", last.text) and block.text[0].islower()
        last.text += ("" if joined else " ") + block.text
        last.page_end = block.page
        last.links += block.links

    def boxes(self, group: list[Block], question: Block | None) -> None:
        """Boxes right after a question are its answer. Others are separate points."""
        if question:
            node = self.clauses[-1]
            node.type = "faq"
            node.text = "\n".join([node.text] + [b.text for b in group])
            node.page_end = group[-1].page
            return
        self.close_until(lambda o: o.kind in ("heading", "lead_in") or o.word or LEAD_IN.search(o.node.text))
        for box in group:
            self.add("paragraph", box, box.text, self.innermost)

    def table(self, block: Block, is_header: bool) -> None:
        """Under the text right before it if that introduces it, otherwise under the section."""
        self.close_until(lambda o: o.kind in ("heading", "lead_in") or o.word
                         or o.node is self.clauses[-1] and LEAD_IN.search(o.node.text))
        self.add("table", block, block.text, None if is_header else self.innermost)


def continues(last: Block, first: Block) -> bool:
    """True if the first block of a page carries on the last one of the page before."""
    if first.type != "text" or first.marker or last.type not in ("text", "list_item"):
        return False
    if first.text[0].islower() or not last.text.endswith((".", ":", "?", "!", ";")):
        return True
    # A new sentence can also belong to the same clause: the line above runs to the
    # margin, and this one is aligned with its text.
    if last.marker:
        aligned = first.bbox[0] > last.bbox[0] + 5
    else:
        aligned = abs(first.bbox[0] - last.bbox[0]) < 3
    return aligned and last.room < text_width(" " + first.text.split()[0])


def cut_in_two(last: Block, first: Block) -> bool:
    """True if the engine cut a sentence between two lines of one page."""
    if first.type != "text" or first.marker or last.type not in ("text", "list_item"):
        return False
    shift = first.bbox[0] - last.bbox[0]
    aligned = 5 < shift < 72 if last.marker else abs(shift) < 3
    directly_below = -3 < last.bbox[1] - first.bbox[3] < 8
    return (first.text[0].islower() and not last.text.endswith((".", ":", "?", "!", ";"))
            and aligned and directly_below)


def numbers_restart(blocks: list[Block]) -> bool:
    """True if articles or chapters each have their own 1, 2, 3."""
    numbers = [b.marker.rstrip(".") for b in blocks if b.marker and DOTTED.fullmatch(b.marker)]
    return len(numbers) > len(set(numbers)) and any(b.marker and TITLED.fullmatch(b.marker) for b in blocks)


def build_clauses(document: ParsedDocument, warn) -> list[ClauseNode]:
    blocks, header = with_title_row(document)
    tree = TreeBuilder(warn, numbers_restart(blocks))
    before_header = blocks.index(header) if header else 0
    index = 0
    while index < len(blocks):
        block = blocks[index]
        previous = blocks[index - 1] if index else None
        if block.type in ("box", "diagram"):
            group = [b for b in blocks[index:] if b.group == block.group]
            is_question = previous and previous.type == "text" and previous.text.endswith("?")
            tree.boxes(group, previous if is_question else None)
            index += len(group)
            continue
        if block.type == "table":
            tree.table(block, block is header)
        elif previous and block.page > previous.page and continues(previous, block):
            tree.continuation(block)
        elif previous and block.page == previous.page and cut_in_two(previous, block):
            tree.continuation(block)
        elif block.marker and TITLED.fullmatch(block.marker):
            tree.titled(block)
            title = blocks[index + 1] if index + 1 < len(blocks) else None
            if not tree.clauses[-1].text and title and title.type == "heading" and not title.marker:
                tree.clauses[-1].text = title.text  # "Article 5" and its title on two lines
                index += 1
        elif block.marker and DOTTED.fullmatch(block.marker):
            tree.numbered(block)
        elif block.marker and LETTERED.fullmatch(block.marker):
            tree.lettered(block)
        elif block.marker:
            tree.bullet(block)
        elif block.type == "heading" and not LEAD_IN.search(block.text):
            tree.heading(block, is_title=index < before_header)
        else:
            if (previous and block.type == "text" and block.text[0].islower()
                    and previous.type in ("text", "list_item") and previous.text[-1].isalnum()):
                warn(block.page, f"May continue the text before it: '{block.text[:60]}'")
            tree.paragraph(block)
        index += 1
    return tree.clauses


# --- policy details --------------------------------------------------------------

def find_header(document: ParsedDocument) -> Block | None:
    """The table on page 1 with the policy number."""
    for block in document.blocks:
        if block.type == "table" and block.page == 1:
            if any(re.match(r"(?i)policy\s*(#|no|number)", row[0]) for row in block.rows):
                return block
    return None


def with_title_row(document: ParsedDocument) -> tuple[list[Block], Block | None]:
    """The blocks and the header table. A title row drawn apart is put back in the table."""
    blocks, header = list(document.blocks), find_header(document)
    index = blocks.index(header) if header else 0
    title = TITLE_ROW.fullmatch(blocks[index - 1].text) if index else None
    if title and 0 < blocks[index - 1].bbox[1] - header.bbox[3] < 20:
        row = list(title.groups()) + [""] * (len(header.rows[0]) - 2)
        header = replace(header, rows=[row] + header.rows, text=" | ".join(row) + "\n" + header.text)
        blocks[index - 1:index + 1] = [header]
    return blocks, header


def read_details(document: ParsedDocument, clauses: list[ClauseNode], warn):
    header = with_title_row(document)[1]
    details = {}
    for row in header.rows if header else []:
        details[row[0].strip(" :")] = " ".join(row[1:]).strip()

    def find(pattern: str) -> str | None:
        return next((v for k, v in details.items() if re.fullmatch(pattern, k, re.I) and v), None)

    number = find(r"policy\s*(#|no\.?|number)")
    title = find(r"policy(\s*(name|title))?") or next(
        (c.text for c in clauses if c.type == "section"), None)
    printed_date = find(r"effective\s*(date|from)")
    effective = read_date(printed_date) if printed_date else None
    for name, value in (("policy number", number), ("title", title), ("effective date", effective)):
        if not value:
            warn(1, f"The {name} could not be read", blocks=True)
    return number, title, effective, details


def read_date(text: str) -> date | None:
    """Reads "18th May,2026" and "15 April 2026". Returns None if it is unsure."""
    found = DATE.findall(text)
    if len(found) != 1:
        return None
    day, month, year = found[0]
    for style in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(f"{day} {month} {year}", style).date()
        except ValueError:
            continue
    return None


# --- corrections -----------------------------------------------------------------

def load_corrections(policy_number: str | None) -> list[dict]:
    if not CORRECTIONS_FILE.exists():
        return []
    entries = json.loads(CORRECTIONS_FILE.read_text(encoding="utf-8"))
    return [e for e in entries if e["policy_number"] == policy_number]


def apply_corrections(clauses: list[ClauseNode], corrections: list[dict], warn) -> list[Unfit]:
    """Returns those that do not fit this document. Each one is also a warning that blocks approval."""
    unfit = []

    def refuse(page: int, message: str) -> None:
        unfit.append(Unfit(entry, message))
        warn(page, message, blocks=True)

    for entry in corrections:
        name = f"{entry['field']} for {entry['printed_number'] or entry['text'][:40]!r}"
        found = [c for c in clauses if c.printed_number == entry["printed_number"]
                 and text_hash(c.text) == entry["text_hash"]]
        if len(found) != 1:
            refuse(1, f"Correction not applied, its text was not found: {name}")
            continue
        clause, value = found[0], entry["new_value"]
        if entry["field"] == "parent":
            parents = [c for c in clauses if c.clause_number == value]
            if len(parents) != 1 or parents[0].position >= clause.position:
                refuse(clause.page_start, f"Correction not applied, no parent {value}: {name}")
                continue
            clause.parent = parents[0].position
        elif entry["field"] == "box_titles":
            if not split_titles(clauses, clause, value.split(" | ")):
                refuse(clause.page_start, f"Correction not applied, titles and boxes do not match: {name}")
        elif entry["field"] in ("clause_number", "flag_note"):
            setattr(clause, entry["field"], value)
        else:
            raise ValueError(f"Unknown field in {CORRECTIONS_FILE.name}: {entry['field']}")
    return unfit


def split_titles(clauses: list[ClauseNode], joined: ClauseNode, titles: list[str]) -> bool:
    """Give the boxes after a line of joined titles their own title each. The words must be
    exactly those of the line, and the boxes must stand right after it on the same page."""
    boxes = clauses[joined.position:joined.position + len(titles)]
    if " ".join(titles) != joined.text or len(boxes) != len(titles) or any(
            (b.parent, b.type, b.page_start) != (joined.parent, "paragraph", joined.page_start)
            for b in boxes):
        return False
    for title, box in zip(titles, boxes):
        box.text = f"{title}\n{box.text}"
    clauses.remove(joined)
    for clause in clauses:
        clause.position -= clause.position > joined.position
        if clause.parent:
            clause.parent -= clause.parent > joined.position
    return True


# --- the whole document ----------------------------------------------------------

def structure(document: ParsedDocument, corrections: list[dict] | None = None) -> Structured:
    """Uses the corrections file unless a list of corrections is given."""
    warnings = list(document.warnings)

    def warn(page: int, message: str, blocks: bool = False) -> None:
        warnings.append({"page": page, "message": message, "blocks": blocks})

    clauses = build_clauses(document, warn)
    number, title, effective, details = read_details(document, clauses, warn)
    if corrections is None:
        corrections = load_corrections(number)
    unfit = apply_corrections(clauses, corrections, warn)
    for entry in corrections:
        if entry["field"] == "box_titles" and all(c.text != entry["text"] for c in clauses):
            settled = f"'{entry['text']}' stands above"  # parse.py asked for this check
            warnings = [w for w in warnings if not w["message"].startswith(settled)]

    seen = set()
    for clause in clauses:
        if clause.clause_number and clause.clause_number in seen:
            warn(clause.page_start, f"Clause number {clause.clause_number} is used twice", blocks=True)
        seen.add(clause.clause_number)
    warnings.sort(key=lambda w: w["page"])
    return Structured(document.source, number, title, effective, details, clauses, warnings, unfit)


def heading_path(clauses: list[ClauseNode], clause: ClauseNode) -> list[ClauseNode]:
    """The clauses above this one, outermost first."""
    path = []
    while clause.parent:
        clause = clauses[clause.parent - 1]
        path.insert(0, clause)
    return path


def outline(document: Structured) -> str:
    """The tree as indented text, to check beside the PDF."""
    lines = [f"{document.title} | {document.policy_number} | effective {document.effective_from}", ""]
    for clause in document.clauses:
        indent = "    " * len(heading_path(document.clauses, clause))
        number = clause.clause_number or "-"
        if clause.printed_number and clause.clause_number == clause.printed_number.rstrip("."):
            printed = ""
        else:
            printed = f" (printed {clause.printed_number})" if clause.printed_number else ""
        pages = str(clause.page_start)
        if clause.page_end != clause.page_start:
            pages += f"-{clause.page_end}"
        text = clause.text.replace("\n", f"\n{indent}      ")
        lines.append(f"{indent}{number}{printed} [{clause.type}, p. {pages}] {text}")
        if clause.flag_note:
            lines.append(f"{indent}      !! UNCLEAR: {clause.flag_note}")
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for file, parsed in parse_files():
        if parsed is None:
            failed = True
            continue
        document = structure(parsed)
        (OUTPUT_DIR / f"{file.stem}.json").write_text(
            json.dumps(asdict(document), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (OUTPUT_DIR / f"{file.stem}.txt").write_text(outline(document), encoding="utf-8")
        flagged = sum(c.flag_note is not None for c in document.clauses)
        print(f"{file.name}: {document.policy_number}, effective {document.effective_from},"
              f" {len(document.clauses)} clauses, {flagged} unclear")
        for warning in document.warnings:
            print(f"  page {warning['page']}: {warning['message']}")
    print(f"Saved in {OUTPUT_DIR}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
