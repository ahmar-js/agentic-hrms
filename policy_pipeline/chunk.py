"""Cut the approved policies into chunks, the pieces of text that the RAG searches.

A chunk is a complete rule: a clause, a list with its introduction, a table, or an FAQ with
its answer. The wording is never changed. Everything is checked before anything is saved, and
nothing is sent to OpenAI here.

Run from the project root:  python -m policy_pipeline.chunk
"""
import hashlib
import re
import sys
import uuid
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import median

from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from policy_pipeline.config import OUTPUT_ROOT
from policy_pipeline.db import get_session
from policy_pipeline.models import Chunk, Clause, Policy, PolicyVersion
from policy_pipeline.save import current_org
from policy_pipeline.structure import LEAD_IN, ClauseNode

OUTPUT_DIR = OUTPUT_ROOT / "chunks"

MAX_CHUNK = 1200  # characters; above this, lists are split between items and texts at sentences
MAX_JOINED = 800  # paragraphs of one section are joined up to this
SHORT_CLAUSE = 100  # clauses under this are grouped

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[^a-z])|\n")

Tree = dict[int | None, list[ClauseNode]]  # position of a clause: what is under it


@dataclass
class Piece:
    """A chunk before it is saved."""
    clause: ClauseNode  # what it is about: the clause, or the section of grouped clauses
    clauses: list[ClauseNode]  # everything in it, in reading order
    heading_path: str
    content: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.heading_path}\n{self.content}".encode()).hexdigest()


# --- the tree --------------------------------------------------------------------

def build_tree(clauses: list[ClauseNode]) -> Tree:
    """What is under each clause. A numbered list that follows its introduction is its sibling
    in the policy; here it is put under the introduction, like any other list."""
    has_children = {c.parent for c in clauses}
    siblings = defaultdict(list)
    for clause in clauses:
        siblings[clause.parent].append(clause)
    tree = defaultdict(list)
    for parent, group in siblings.items():
        intro = None
        for clause in group:
            # A numbered heading is a section of its own, not an item of the list.
            if intro and clause.clause_number and clause.type != "section":
                tree[intro.position].append(clause)
                continue
            tree[parent].append(clause)
            introduces = clause.type == "paragraph" and LEAD_IN.search(clause.text)
            intro = clause if introduces and clause.position not in has_children else None
    return tree


def with_nested(tree: Tree, clause: ClauseNode) -> list[ClauseNode]:
    """The clause and everything under it, in reading order."""
    return [clause] + [c for child in tree.get(clause.position, []) for c in with_nested(tree, child)]


def line(clause: ClauseNode) -> str:
    return " ".join(filter(None, (clause.clause_number, clause.text)))


def render(clauses: list[ClauseNode]) -> str:
    return "\n".join(line(c) for c in clauses)


def is_title(title: str, clause: ClauseNode) -> bool:
    def plain(text: str) -> str:
        return re.sub(r"\W", "", text.casefold().replace("&", "and"))
    return clause.type == "section" and plain(title) == plain(clause.text)


# --- cutting ---------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    """The text in parts of up to MAX_CHUNK. A sentence that is longer than that stays whole."""
    parts, start, end = [], 0, 0
    for stop in [m.span() for m in SENTENCE_END.finditer(text)] + [(len(text), len(text))]:
        if stop[0] - start > MAX_CHUNK and end:
            parts.append(text[start:end].rstrip())
            start, end = resume, 0
        end, resume = stop
    return parts + [text[start:]]


def split_clause(tree: Tree, clause: ClauseNode, intros=()) -> list[tuple[list[ClauseNode], str]]:
    """A clause with everything under it, in as few chunks as fit. The introductions above an
    item are repeated in each one."""
    above = [*intros, clause]
    everything = above + with_nested(tree, clause)[1:]
    if len(render(everything)) <= MAX_CHUNK or clause.type in ("table", "faq"):
        return [(everything, render(everything))]
    items = tree.get(clause.position, [])
    if not items:
        parts = split_sentences(line(clause)) if len(clause.text) > MAX_CHUNK else [line(clause)]
        return [(above, "\n".join([line(c) for c in intros] + [part])) for part in parts]

    chunks, current = [], []

    def close() -> None:
        if current:
            chunks.append((above + current, render(above + current)))
            current.clear()

    for item in items:
        nested = with_nested(tree, item)
        if len(render(above + current + nested)) > MAX_CHUNK:
            close()
        if len(render(above + nested)) > MAX_CHUNK:
            chunks += split_clause(tree, item, above)
        else:
            current += nested
    close()
    return chunks


def join(clauses: list[ClauseNode], limit: int) -> list[list[ClauseNode]]:
    """Whole neighbours together, up to the limit."""
    groups = [[]]
    for clause in clauses:
        if groups[-1] and len(render(groups[-1] + [clause])) > limit:
            groups.append([])
        groups[-1].append(clause)
    return groups


def make_chunks(title: str, clauses: list[ClauseNode]) -> list[Piece]:
    tree = build_tree(clauses)
    pieces = []

    def walk(section: ClauseNode | None, path: list[str]) -> None:
        """The chunks of one section. Its subsections are walked with a longer path."""
        children = tree.get(section and section.position, [])
        single = [c for c in children if c.type == "clause"]
        group_short = len(single) > 1 and all(
            len(c.text) < SHORT_CLAUSE and c.position not in tree for c in single)

        def kind(clause: ClauseNode):
            if clause.type == "paragraph" and clause.position not in tree:
                return "paragraphs"
            return "short" if clause.type == "clause" and group_short else clause.position

        heading_path = " > ".join(path)
        for key, run in groupby(children, kind):
            run = list(run)
            if key in ("paragraphs", "short"):
                for group in join(run, MAX_JOINED if key == "paragraphs" else MAX_CHUNK):
                    if len(group) > 1:
                        pieces.append(Piece(section or group[0], group, heading_path, render(group)))
                        continue
                    pieces.extend(Piece(group[0], part, heading_path, content)
                                  for part, content in split_clause(tree, group[0]))
            elif run[0].type == "section" and run[0].position in tree:
                same = section is None and is_title(title, run[0])
                walk(run[0], path if same else path + [line(run[0])])
            elif not is_title(title, run[0]):
                pieces.extend(Piece(run[0], part, heading_path, content)
                              for part, content in split_clause(tree, run[0]))

    walk(None, [title])
    return sorted(pieces, key=lambda p: p.clauses[0].position)


# --- checks ----------------------------------------------------------------------

def check_chunks(title: str, clauses: list[ClauseNode], pieces: list[Piece]) -> list[str]:
    """What is wrong with the chunks. Nothing may be saved unless this is empty."""
    tree, problems = build_tree(clauses), []
    by_position = {c.position: c for c in clauses}
    whole = defaultdict(int)  # position: in how many chunks the clause is complete
    parts = defaultdict(list)  # position: the parts of a clause that was split
    for number, piece in enumerate(pieces, 1):
        inside = [by_position[c.position] for c in piece.clauses]
        *before, last = inside
        start = render(before) + "\n" if before else ""
        if piece.content == render(inside):
            for clause in inside:
                whole[clause.position] += 1
        elif piece.content.startswith(start) and len(line(last)) > MAX_CHUNK:
            for clause in before:
                whole[clause.position] += 1
            parts[last.position].append(piece.content[len(start):])
        else:
            problems.append(f"Chunk {number} is not the exact text of its clauses")

    paths = {name for piece in pieces for name in piece.heading_path.split(" > ")}
    intro_of = {item.position: position for position, items in tree.items() for item in items
                if position and by_position[position].type != "section"}
    for clause in clauses:
        name = f"{line(clause)[:60]!r} (page {clause.page_start})"
        count, is_intro = whole[clause.position], clause.position in tree
        if clause.type == "section" and not count:
            if not is_title(title, clause) and not all(n in paths for n in line(clause).split(" > ")):
                problems.append(f"Heading is not in any chunk: {name}")
        elif not count and " ".join(parts[clause.position]).split() != line(clause).split():
            problems.append(f"Not in any chunk, or its words changed: {name}")
        if count > 1 and not is_intro or count and parts[clause.position]:
            problems.append(f"Repeated, but not an introduction: {name}")
        if clause.type in ("table", "faq") and count != 1:
            problems.append(f"Not whole in one chunk: {name}")
        if clause.type == "faq" and not re.search(r"\?\s*\n\s*\S", clause.text):
            problems.append(f"FAQ without a question and its answer: {name}")
        intro = intro_of.get(clause.position)
        if intro and any(clause in p.clauses and by_position[intro] not in p.clauses for p in pieces):
            problems.append(f"List item without its introduction: {name}")
    return problems


# --- saving ----------------------------------------------------------------------

def load_clauses(session: Session, version: PolicyVersion) -> tuple[list[ClauseNode], dict[int, uuid.UUID]]:
    """The saved clauses in reading order, and their ids by position."""
    rows = session.scalars(
        select(Clause).where(Clause.version_id == version.id).order_by(Clause.position)).all()
    positions = {row.id: row.position for row in rows}
    clauses = [ClauseNode(
        row.position, positions.get(row.parent_id), row.type, row.clause_number, row.printed_number,
        row.text, row.page_start, row.page_end, row.links, row.flag_note) for row in rows]
    return clauses, {position: id for id, position in positions.items()}


def save_chunks(session: Session, version: PolicyVersion, pieces: list[Piece],
                ids: dict[int, uuid.UUID]) -> int:
    """Replace the chunks of a version. Returns how many kept an embedding they already had,
    from this version or an earlier one."""
    if version.status != "approved":
        raise ValueError("Only an approved version can be cut into chunks")
    embeddings = {row.content_hash: (row.embedding, row.embedding_model) for row in session.execute(
        select(Chunk.content_hash, Chunk.embedding, Chunk.embedding_model).where(
            Chunk.org_id == version.org_id, Chunk.embedding.is_not(None),
            Chunk.content_hash.in_({p.content_hash for p in pieces})))}
    session.execute(delete(Chunk).where(Chunk.version_id == version.id))
    for position, piece in enumerate(pieces, 1):
        embedding, model = embeddings.get(piece.content_hash, (None, None))
        session.add(Chunk(
            org_id=version.org_id, version_id=version.id, clause_id=ids[piece.clause.position],
            position=position, clause_positions=[c.position for c in piece.clauses],
            clause_numbers=[c.clause_number for c in piece.clauses if c.clause_number],
            heading_path=piece.heading_path, content=piece.content, content_hash=piece.content_hash,
            embedding=embedding, embedding_model=model))
    session.flush()
    return sum(p.content_hash in embeddings for p in pieces)


# --- output ----------------------------------------------------------------------

def sizes(pieces: list[Piece]) -> str:
    lengths = [len(p.content) for p in pieces] or [0]
    return f"{len(pieces)} chunks, median {median(lengths):.0f}, largest {max(lengths)} characters"


def readable(policy: Policy, version: PolicyVersion, pieces: list[Piece]) -> str:
    """The chunks as text, to review. Notes on unclear clauses are shown but are not in the chunk."""
    lines = [f"{policy.title} | {policy.policy_number} | version {version.version}", sizes(pieces)]
    for number, piece in enumerate(pieces, 1):
        first, last = min(c.page_start for c in piece.clauses), max(c.page_end for c in piece.clauses)
        pages = f"p. {first}" if first == last else f"p. {first}-{last}"
        lines += ["", f"--- {number} | {pages} | {len(piece.content)} characters", f"[{piece.heading_path}]",
                  piece.content]
        lines += [f"!! UNCLEAR (not in the chunk): {c.flag_note}" for c in piece.clauses if c.flag_note]
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    reports, everything, failed = {}, [], False
    try:
        with get_session() as session:  # one transaction: all policies are saved, or none
            rows = session.execute(
                select(PolicyVersion, Policy).join(Policy, Policy.id == PolicyVersion.policy_id).where(
                    PolicyVersion.org_id == current_org(session), PolicyVersion.status == "approved")
                .order_by(PolicyVersion.file_path)).all()
            if not rows:
                sys.exit("No approved policies. Approve them first with policy_pipeline.approve")
            cut = []
            for version, policy in rows:
                clauses, ids = load_clauses(session, version)
                pieces = make_chunks(policy.title, clauses)
                for problem in check_chunks(policy.title, clauses, pieces):
                    failed = True
                    print(f"{policy.title}: {problem}")
                cut.append((version, policy, pieces, ids))
            if failed:
                sys.exit("Nothing was saved")
            for version, policy, pieces, ids in cut:
                kept = save_chunks(session, version, pieces, ids)
                print(f"{policy.title}: {sizes(pieces)}, {kept} already embedded")
                reports[f"{Path(version.file_path).stem} v{version.version}.txt"] = readable(
                    policy, version, pieces)
                everything += pieces
    except OperationalError as error:
        sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in reports.items():
        (OUTPUT_DIR / name).write_text(text, encoding="utf-8")
    print(f"Total: {sizes(everything)}\nRead them in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
