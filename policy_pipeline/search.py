"""Find the chunks that match a question, with the clauses they refer to.

Chunks are ranked by meaning: the question is sent to OpenAI to be embedded, and compared with
the embedding of each chunk. A clause number in the question is looked up directly, because
numbers carry no meaning. An LLM also rewrites the question in the wording of a policy, and new
results from that are added at the end. No answer is written here.

Run from the project root:  python -m policy_pipeline.search "question"
"""
import re
import sys
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from openai import OpenAI, OpenAIError
from sqlalchemy import or_, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from policy_pipeline.chunk import MAX_CHUNK, line, load_clauses, render, with_nested
from policy_pipeline.config import settings
from policy_pipeline.db import get_session
from policy_pipeline.index import embed, explain, openai_client
from policy_pipeline.models import Chunk, Clause, Policy, PolicyVersion
from policy_pipeline.save import current_org
from policy_pipeline.structure import ClauseNode

TOP = 10  # results for the question itself
EXTRA = 5  # new results added from the rewritten question

REWRITE = (
    "Rewrite the employee's question the way a company's written HR policies would word the subject: formal, "
    "general terms instead of everyday words, brand names or personal details. Keep its meaning. Do not answer "
    "it and do not add facts. Return only the rewritten question.")

# "1.5.1.6" or "13.2(a)", never a part of a longer number.
NUMBER = r"(?<![\w.])\d+(?:\.\d+)*(?:\([a-z]\))?(?!\w|\.\d|\()"
# "Clause 4.3" or "Sections 4.3, 4.4 and 5"
AFTER_WORD = rf"(?i)\b(?:clause|section|paragraph|article)s?\s+({NUMBER}(?:\s*(?:,|and|or|&|to)\s*{NUMBER})*)"
NAMED = re.compile(AFTER_WORD + r"(?!\s+of\s+(?!this\b))")  # not "Section 5 of the Factories Act"
IN_QUESTION = re.compile(AFTER_WORD)  # "clause 1.3.6 of the Resignation policy" is fine here
LONG_NUMBER = r"(?<![\w.])\d+(?:\.\d+){2,}(?!\w|\.\d)"  # "1.5.1.8" can only be a clause
UNIT = r"(?!\s*-?\s*(?:hours?|hrs?|days?|weeks?|months?|years?|minutes?|mins?|times|percent|%))"


@dataclass
class Part:
    """One clause of a result, so that it can be cited by itself."""
    position: int
    clause_number: str  # its own, or empty
    section: str  # the heading it is under
    pages: tuple[int, int]
    text: str  # with its number
    flag_note: str | None


@dataclass
class Related:
    """Clauses that help to read a result. They did not match the question themselves."""
    why: str  # parent or referred to
    clause_numbers: list[str]  # the section's number if the text itself has none
    positions: list[int]
    pages: tuple[int, int]
    text: str
    links: list[str]
    flag_notes: dict[str, str]  # clause number: why it is unclear
    parts: list[Part]


@dataclass
class Result:
    policy_number: str
    policy_title: str
    heading_path: str
    clause_numbers: list[str]
    positions: list[int]
    pages: tuple[int, int]
    text: str
    links: list[str]
    flag_notes: dict[str, str]
    parts: list[Part]
    similarity: float  # cosine similarity to the question
    found_by: str  # meaning, number if the question names the clause, or rewritten question
    related: list[Related] = field(default_factory=list)


# --- ranking ---------------------------------------------------------------------

def searchable(org_id: uuid.UUID, today: date) -> tuple:
    """Only this organisation, approved versions, and in effect today."""
    return (PolicyVersion.org_id == org_id, PolicyVersion.status == "approved",
            PolicyVersion.effective_from <= today,
            or_(PolicyVersion.effective_to.is_(None), PolicyVersion.effective_to >= today))


def rewrite(client: OpenAI, question: str) -> str:
    """The question in the wording of a policy, or empty if that failed: the search works without it."""
    try:
        response = client.responses.create(
            model=settings.rewrite_model, instructions=REWRITE, input=question,
            reasoning={"effort": "none"}, store=False)
    except OpenAIError:
        return ""
    return response.output_text.strip()


def by_meaning(session: Session, vector: list[float], conditions: tuple, limit: int = TOP) -> list[uuid.UUID]:
    return list(session.scalars(
        select(Chunk.id).join(PolicyVersion, PolicyVersion.id == Chunk.version_id)
        .where(*conditions, Chunk.embedding_model == settings.embedding_model)
        .order_by(Chunk.embedding.cosine_distance(vector), Chunk.id).limit(limit)))


def numbers_in(question: str) -> list[str]:
    """Clause numbers in the question. "4.5 hours" is not one."""
    named = [n for group in IN_QUESTION.findall(question) for n in re.findall(NUMBER, group)]
    return list(dict.fromkeys(named + re.findall(LONG_NUMBER, question)))


def words(text: str) -> set[str]:
    """To compare a question with a policy title. Short words count only as capitals, such as "IT"."""
    found = re.findall(r"\w+", text)
    return {w.lower() for w in found if len(w) > 3} - {"policy"} | {w for w in found if len(w) <= 3 and w.isupper()}


def by_number(session: Session, question: str, vector: list[float], conditions: tuple) -> list[uuid.UUID]:
    """Chunks of the clauses that the question names by number, or of everything under a section.
    Policies can share a number, so the policies that the question also names are preferred."""
    numbers = numbers_in(question)
    if not numbers:
        return []
    rows = session.execute(
        select(Clause, PolicyVersion, Policy.title)
        .join(PolicyVersion, PolicyVersion.id == Clause.version_id)
        .join(Policy, Policy.id == PolicyVersion.policy_id)
        .where(*conditions, Clause.clause_number.in_(numbers))).all()
    named = [len(words(question) & words(title)) for _, _, title in rows]
    ids = [id for (clause, version, _), count in zip(rows, named) if count == max(named)
           for id in PolicyText(session, version).chunks_under(clause.position)]
    return list(session.scalars(
        select(Chunk.id).where(Chunk.id.in_(ids)).order_by(Chunk.embedding.cosine_distance(vector), Chunk.id)))


# --- related clauses -------------------------------------------------------------

def references(clause: ClauseNode, numbers: set[str]) -> list[str]:
    """Numbers of other clauses of this policy that the clause or its note refers to."""
    found = [n for named in NAMED.findall(clause.text) for n in re.findall(NUMBER, named)]
    if clause.flag_note:
        found += re.findall(NUMBER + UNIT, clause.flag_note)
    return [n for n in dict.fromkeys(found) if n in numbers and n != clause.clause_number]


class PolicyText:
    """The clauses and chunks of one version, to look up what belongs to a chunk."""

    def __init__(self, session: Session, version: PolicyVersion):
        clauses, _ = load_clauses(session, version)
        self.clauses = {c.position: c for c in clauses}
        self.by_number = {c.clause_number: c for c in clauses if c.clause_number}
        self.children = defaultdict(list)
        for clause in clauses:
            self.children[clause.parent].append(clause)
        self.chunks = session.execute(
            select(Chunk.id, Chunk.clause_positions).where(Chunk.version_id == version.id)
            .order_by(Chunk.position)).all()

    def of(self, positions: list[int]) -> list[ClauseNode]:
        return [self.clauses[p] for p in positions]

    def chunks_under(self, position: int) -> list[uuid.UUID]:
        """The chunks with this clause or, for a section, with anything under it."""
        clause = self.clauses[position]
        wanted = {c.position for c in with_nested(self.children, clause)} if clause.type == "section" else {position}
        return [c.id for c in self.chunks if wanted.intersection(c.clause_positions)]

    def number(self, clause: ClauseNode) -> str:
        """Its own number, or for unnumbered text the number of the section it is in."""
        while not clause.clause_number and clause.parent:
            clause = self.clauses[clause.parent]
        return clause.clause_number or ""

    def part(self, clause: ClauseNode) -> Part:
        section = clause
        while section.type != "section" and section.parent:
            section = self.clauses[section.parent]
        return Part(clause.position, clause.clause_number or "", line(section) if section is not clause else "",
                    (clause.page_start, clause.page_end), line(clause), clause.flag_note)

    def describe(self, clauses: list[ClauseNode]) -> dict:
        """What a result and a related clause both return."""
        own = [c.clause_number for c in clauses if c.clause_number]
        return {"clause_numbers": own or [n for n in [self.number(clauses[0])] if n],
                "positions": [c.position for c in clauses],
                "pages": (min(c.page_start for c in clauses), max(c.page_end for c in clauses)),
                "links": [link for c in clauses for link in c.links],
                "flag_notes": {self.number(c): c.flag_note for c in clauses if c.flag_note},
                "parts": [self.part(c) for c in clauses]}

    def referred(self, number: str) -> list[ClauseNode]:
        """A clause as it is in its chunk, so with its introduction. A section with everything
        under it, or only its heading if that is too long."""
        clause = self.by_number[number]
        for chunk in self.chunks:
            if clause.position in chunk.clause_positions:
                return self.of(chunk.clause_positions)
        everything = with_nested(self.children, clause)
        return everything if len(render(everything)) <= MAX_CHUNK else [clause]

    def related(self, positions: list[int]) -> list[tuple[str, list[ClauseNode]]]:
        found = []
        inside = self.of(positions)
        for clause in inside:
            for number in references(clause, set(self.by_number)):
                found.append(("referred to", self.referred(number)))
        if inside[0].parent:
            found.append(("parent", [self.clauses[inside[0].parent]]))
        return found


# --- the search ------------------------------------------------------------------

def search(session: Session, question: str, client: OpenAI | None = None, today: date | None = None,
           limit: int = TOP, org_id: uuid.UUID | None = None) -> list[Result]:
    """The best results first, then up to 5 new ones from the rewritten question."""
    org_id = org_id or current_org(session)
    if not question.strip():
        return []
    client = client or openai_client()
    rewritten = rewrite(client, question)
    (vector, *other), _ = embed(client, [question, rewritten] if rewritten else [question])
    conditions = searchable(org_id, today or date.today())
    numbered = by_number(session, question, vector, conditions)
    best = list(dict.fromkeys(numbered + by_meaning(session, vector, conditions, limit)))[:limit]
    extra = [id for v in other for id in by_meaning(session, v, conditions, limit + EXTRA) if id not in best][:EXTRA]
    best += extra

    rows = {row.Chunk.id: row for row in session.execute(
        select(Chunk, PolicyVersion, Policy, (1 - Chunk.embedding.cosine_distance(vector)).label("similarity"))
        .join(PolicyVersion, PolicyVersion.id == Chunk.version_id)
        .join(Policy, Policy.id == PolicyVersion.policy_id)
        .where(Chunk.id.in_(best)))}
    policies = {}
    results = []
    for id in best:
        chunk, version, policy, similarity = rows[id]
        if version.id not in policies:
            policies[version.id] = PolicyText(session, version)
        results.append(Result(
            policy_number=policy.policy_number, policy_title=policy.title, heading_path=chunk.heading_path,
            text=chunk.content, similarity=similarity,
            found_by="number" if id in numbered else "rewritten question" if id in extra else "meaning",
            **policies[version.id].describe(policies[version.id].of(chunk.clause_positions))))

    # A clause is listed once, and not as related if it is already one of the matches.
    top = [(result, rows[id].PolicyVersion.id) for result, id in zip(results, best)]
    matched, listed = defaultdict(set), set()
    for result, version_id in top:
        matched[version_id].update(result.positions)
    for result, version_id in top:
        for why, clauses in policies[version_id].related(result.positions):
            key = (version_id, *[c.position for c in clauses])
            if key in listed or matched[version_id].issuperset(key[1:]):
                continue
            listed.add(key)
            result.related.append(Related(why=why, text=render(clauses), **policies[version_id].describe(clauses)))
    return results


def show(results: list[Result]) -> str:
    def notes(item: Result | Related, indent: str) -> list[str]:
        return ([f"{indent}!! UNCLEAR {number}: {note}" for number, note in item.flag_notes.items()]
                + [f"{indent}Link: {link}" for link in item.links])

    def pages(item: Result | Related) -> str:
        first, last = item.pages
        return f"p. {first}" if first == last else f"p. {first}-{last}"

    lines = []
    for number, result in enumerate(results, 1):
        lines += [f"{number}. {result.heading_path}",
                  f"   {result.policy_number}, clause {', '.join(result.clause_numbers) or '-'},"
                  f" {pages(result)}, similarity {result.similarity:.2f}"
                  + (", named in the question" if result.found_by == "number" else "")
                  + (", found by the rewritten question" if result.found_by == "rewritten question" else ""),
                  "   " + result.text.replace("\n", "\n   ")] + notes(result, "   ")
        for item in result.related:
            text = item.text.replace("\n", "\n          ")
            lines += [f"       related, {item.why} ({pages(item)}):", f"          {text}"] + notes(item, "          ")
        lines.append("")
    return "\n".join(lines) or "Nothing was found"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('Give a question:  python -m policy_pipeline.search "question"')
    try:
        with get_session() as session:
            print(show(search(session, question)))
    except OpenAIError as error:
        sys.exit(explain(error))
    except OperationalError as error:
        sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")


if __name__ == "__main__":
    main()
