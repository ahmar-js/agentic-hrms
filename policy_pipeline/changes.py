"""Compare a new version of a policy with the approved version that it replaces.

Lists the clauses that were added, removed, changed or renumbered, and the corrections and notes
that no longer fit. Nothing is stored or decided here: it is for the person who approves.
"""
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from policy_pipeline.chunk import load_clauses
from policy_pipeline.models import Correction, Policy, PolicyVersion
from policy_pipeline.save import CORRECTION_FIELDS, file_hash
from policy_pipeline.search import references
from policy_pipeline.structure import ClauseNode, Structured, heading_path, text_hash
from policy_pipeline.validate import Finding

SAME_RULE = 0.5  # share of the words in common; below this it is another rule with the same number
SAME_RULE_ELSEWHERE = 0.75  # stricter if the number is not the same either


@dataclass
class Change:
    kind: str  # added, removed, changed, renumbered, changed and renumbered, moved
    old_name: str
    new_name: str
    old_text: str
    new_text: str


@dataclass
class Lapsed:
    """A correction or note of the replaced version that does not fit the new one."""
    entry: dict
    name: str
    old_text: str
    new: ClauseNode | None  # the same clause now, or what has its number now
    new_name: str
    replaced: bool = False  # `new` is another rule that only has the same number


@dataclass
class Comparison:
    findings: list[Finding]  # those of validate.py, with what the older versions explain
    version: int | None = None  # the version that is replaced
    effective_from: date | None = None
    changes: list[Change] = field(default_factory=list)
    lapsed: list[Lapsed] = field(default_factory=list)


# --- which clause is which -------------------------------------------------------

def similarity(a: str, b: str) -> float:
    """How much of the wording two texts share, from 0 to 1."""
    a, b = (re.findall(r"\w+", text.lower()) for text in (a, b))
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def section_of(clauses: list[ClauseNode], clause: ClauseNode) -> ClauseNode | None:
    """The nearest clause above with a number, or the heading."""
    return next((c for c in reversed(heading_path(clauses, clause)) if c.clause_number or c.type == "section"), None)


def is_header(clause: ClauseNode) -> bool:
    return clause.type == "table" and clause.parent is None


def match_clauses(old: list[ClauseNode], new: list[ClauseNode]) -> dict[int, int]:
    """Positions of the old clauses with the position of the same clause in the new version."""
    pairs: dict[int, int] = {}

    def match(olds, news, same, score=lambda a, b: 1.0, least: float = 1.0) -> None:
        """Pair what is left, the most similar first and otherwise in reading order."""
        taken = set(pairs.values())
        news = [n for n in news if n.position not in taken]
        found = [(-score(o.text, n.text), o.position, n.position) for o in olds if o.position not in pairs
                 for n in news if same(o, n)]
        for value, o, n in sorted(found):
            if -value >= least and o not in pairs and n not in taken:
                pairs[o] = n
                taken.add(n)

    def same_text(o, n) -> bool:
        return o.text == n.text

    def same_section(o, n) -> bool:
        above, now = section_of(old, o), section_of(new, n)
        if above is None or now is None:
            return above is now
        if above.position in pairs:
            return pairs[above.position] == now.position
        return above.clause_number is not None and above.clause_number == now.clause_number

    numbered = [[c for c in side if c.clause_number] for side in (old, new)]
    match(*numbered, lambda o, n: o.clause_number == n.clause_number and same_text(o, n))
    match(*numbered, same_text)
    match(*numbered, lambda o, n: o.clause_number == n.clause_number, similarity, SAME_RULE)
    match(*numbered, lambda o, n: True, similarity, SAME_RULE_ELSEWHERE)

    other = [[c for c in side if not c.clause_number] for side in (old, new)]
    headings = [[c for c in side if c.type == "section"] for side in other]
    match(*headings, same_text)
    match(*headings, lambda o, n: True, similarity, SAME_RULE)
    match(*other, lambda o, n: is_header(o) and is_header(n))
    match(*other, lambda o, n: same_text(o, n) and same_section(o, n))
    match(*other, lambda o, n: o.type == n.type and same_section(o, n), similarity, SAME_RULE)
    match(old, new, same_text)  # moved to another section, or it has a number now
    return pairs


# --- what changed ----------------------------------------------------------------

def name(clauses: list[ClauseNode], clause: ClauseNode) -> str:
    if clause.clause_number:
        return clause.clause_number
    if is_header(clause):
        return "Header table"
    if clause.type == "section":
        return "Heading"
    section = section_of(clauses, clause)
    kind = {"table": "Table", "faq": "Question"}.get(clause.type, "Text")
    return f"{kind} in {section.clause_number or section.text}" if section else kind


def differences(old: ClauseNode, new: ClauseNode) -> tuple[str, str]:
    """The two texts. Of a table only the rows that differ."""
    if old.text == new.text:
        return tuple("Link: " + (", ".join(c.links) or "none") for c in (old, new))
    if old.type == new.type == "table":
        rows = [Counter(c.text.split("\n")) for c in (old, new)]
        parts = ["\n".join(row for row in c.text.split("\n") if other[row] < own[row])
                 for c, own, other in ((old, *rows), (new, *rows[::-1]))]
        if any(parts):
            return parts[0], parts[1]
    return old.text, new.text


def find_changes(old: list[ClauseNode], new: list[ClauseNode], pairs: dict[int, int]) -> list[Change]:
    """In reading order. A clause that is only on another page has not changed."""
    found = []
    place = 0.0
    for clause in old:
        if clause.position not in pairs:
            found.append((place + 0.5, Change("removed", name(old, clause), "", clause.text, "")))
            continue
        now = new[pairs[clause.position] - 1]
        place = now.position
        same_text = clause.text == now.text
        if clause.clause_number != now.clause_number:
            kind = "renumbered" if same_text else "changed and renumbered"
        elif not same_text or clause.links != now.links:
            kind = "changed"
        else:
            above, section = section_of(old, clause), section_of(new, now)
            if clause.clause_number or above is section is None or (
                    above and section and pairs.get(above.position, section.position) == section.position):
                continue
            kind = "moved"
        texts = (clause.text, now.text) if kind in ("renumbered", "moved") else differences(clause, now)
        found.append((place, Change(kind, name(old, clause), name(new, now), *texts)))
    kept = set(pairs.values())
    found += [(c.position, Change("added", "", name(new, c), "", c.text)) for c in new if c.position not in kept]
    return [change for _, change in sorted(found, key=lambda item: item[0])]


def affected_references(old: list[ClauseNode], new: list[ClauseNode], pairs: dict[int, int]) -> list[Finding]:
    """Clauses and notes that stayed the same, but point to a clause that did not."""
    now = {c.clause_number: new[pairs[c.position] - 1] if c.position in pairs else None
           for c in old if c.clause_number}
    before = {c.clause_number: c for c in old if c.clause_number}
    gone = {n for n, c in now.items() if c is None or c.clause_number != n}
    changed = gone | {n for n, c in now.items() if c and c.text != before[n].text}
    unchanged = {new_position for old_position, new_position in pairs.items()
                 if old[old_position - 1].text == new[new_position - 1].text}
    found = []
    for clause in new:
        if clause.position not in unchanged:
            continue
        plain = ClauseNode(**{**vars(clause), "flag_note": None})
        in_text = references(plain, gone)
        in_note = [n for n in references(clause, changed) if n not in references(plain, changed)]
        found += [Finding(clause.page_start, f"{name(new, clause)} refers to {n}, which was removed or has"
                                             " another number now") for n in in_text]
        found += [Finding(clause.page_start, f"The note on {name(new, clause)} mentions {n}, which is not the same"
                                             " now: check that the note is still right") for n in in_note]
    return found


# --- corrections and notes that no longer fit ------------------------------------

def key(entry) -> tuple:
    """A correction from the file or from the database, to compare them."""
    return tuple(entry[f] if isinstance(entry, dict) else getattr(entry, f) for f in CORRECTION_FIELDS)


def find_lapsed(entry: dict, old: list[ClauseNode], new: list[ClauseNode], pairs: dict[int, int]) -> Lapsed:
    clause = next((c for c in old if c.printed_number == entry["printed_number"]
                   and text_hash(c.text) == entry["text_hash"]), None)
    if not clause:  # a line of joined titles is not a clause any more
        return Lapsed(entry, entry["printed_number"] or "Text", entry["text"], None, "")
    now = new[pairs[clause.position] - 1] if clause.position in pairs else None
    same_number = next((c for c in new if c.clause_number and c.clause_number == clause.clause_number), None)
    found = now or same_number
    return Lapsed(entry, name(old, clause), clause.text, found, name(new, found) if found else "", now is None)


def compare(session: Session, org_id, file: Path, document: Structured, findings: list[Finding]) -> Comparison:
    """A correction of the replaced version that no longer fits is for the reviewer to check. One
    that never belonged to a version of this policy stays a must fix."""
    versions = session.scalars(select(PolicyVersion).join(Policy, Policy.id == PolicyVersion.policy_id).where(
        Policy.org_id == org_id, Policy.policy_number == document.policy_number)).all()
    digest = file_hash(file)
    own = next((v for v in versions if v.file_hash == digest), None)
    others = [v for v in versions if v is not own]
    approved = [v for v in others if v.status == "approved" and not (
        own and own.status == "approved" and v.effective_from >= own.effective_from)]
    replaced = max(approved, key=lambda v: v.effective_from, default=None)
    stored = {v.id: {key(c) for c in session.scalars(select(Correction).where(Correction.version_id == v.id))}
              for v in others}

    old = load_clauses(session, replaced)[0] if replaced else []
    pairs = match_clauses(old, document.clauses)
    result = Comparison(list(findings))
    for unfit in document.unfit:
        holders = [v for v in others if key(unfit.entry) in stored[v.id]]
        if not holders:
            continue
        what = "note" if unfit.entry["field"] == "flag_note" else f"correction ({unfit.entry['field']})"
        if replaced in holders:
            lapsed = find_lapsed(unfit.entry, old, document.clauses, pairs)
            result.lapsed.append(lapsed)
            message = f"The {what} on {lapsed.name} no longer fits: see 'Corrections and notes that no longer fit'"
        else:
            message = (f"The {what} on {unfit.entry['printed_number'] or unfit.entry['text'][:40]!r} belongs only to"
                       f" version {holders[0].version}")
        result.findings = [f for f in result.findings if f.message != unfit.message] + [Finding(1, message)]
    if replaced:
        result.version, result.effective_from = replaced.version, replaced.effective_from
        result.changes = find_changes(old, document.clauses, pairs)
        result.findings += affected_references(old, document.clauses, pairs)
        if document.effective_from and document.effective_from <= replaced.effective_from:
            result.findings.append(Finding(1, f"Starts on {document.effective_from}, but the approved version"
                f" {replaced.version} starts on {replaced.effective_from}: it cannot be approved"))
    result.findings.sort(key=lambda f: (not f.blocks, f.page))
    return result


# --- to read ---------------------------------------------------------------------

def quote(label: str, text: str) -> str:
    return f"  - {label}: " + text.replace("\n", "\n    ")


def show_changes(result: Comparison) -> str:
    if result.version is None:
        return "New policy: no approved version has this policy number."
    lines = [f"Compared with version {result.version}, effective from {result.effective_from}.", ""]
    for change in result.changes:
        if change.kind in ("renumbered", "changed and renumbered", "moved"):
            title = f"**{change.old_name}** {change.kind} to **{change.new_name}**"
        else:
            title = f"**{change.new_name or change.old_name}** {change.kind}"
        lines.append(f"- {title}")
        if change.kind in ("renumbered", "moved"):
            lines.append(quote("Same text", change.new_text))
            continue
        lines += [quote("Old", change.old_text or "(nothing)")] if change.kind != "added" else []
        lines += [quote("New", change.new_text or "(nothing)")] if change.kind != "removed" else []
    return "\n".join(lines + ([] if result.changes else ["Nothing changed."]))


def show_lapsed(result: Comparison, policy_number: str, with_entries: bool = True) -> str:
    """Old text, new text and note together, and how to write the note for the new text."""
    lines = []
    for item in result.lapsed:
        entry, now = item.entry, item.new
        lines.append(f"- **{item.name}**")
        lines.append(quote("Old text", item.old_text))
        if not now:
            lines.append(quote("New text", "(the clause was removed)"))
        elif item.replaced:
            lines.append(quote("New text", f"(the clause was removed; {item.new_name} is another rule now) {now.text}"))
        else:
            moved = f"({item.new_name} now) " if item.new_name != item.name else ""
            lines.append(quote("New text", moved + ("the same" if now.text == item.old_text else now.text)))
        lines.append(quote("Note" if entry["field"] == "flag_note" else f"Correction of {entry['field']}",
                           entry["new_value"]))
        if with_entries and now and entry["field"] != "box_titles":
            again = {**entry, "printed_number": now.printed_number, "text": now.text[:100],
                     "text_hash": text_hash(now.text), "approved_by": "YOUR NAME"}
            lines += ["  - Entry for the new text:", "", "    ```json",
                      *("    " + line for line in json.dumps(again, ensure_ascii=False, indent=2).split("\n")),
                      "    ```"]
    if not lines:
        return "None."
    where = "add the entry shown under it" if with_entries else "add the entry shown in the review report"
    return "\n".join([*lines, "", f"If a clause is still unclear, {where} to docs/corrections.json, with the note"
                      " written for the new text and your name. Keep the old entry: it belongs to the old version."
                      " Then prepare the policy again. If the new version is already approved, run instead:"
                      f' python -m policy_pipeline.approve "{policy_number}" --notes'])
