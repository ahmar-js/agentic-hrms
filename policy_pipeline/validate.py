"""Check the parsed policies and write a review report for each one.

"Must fix" means the pipeline cannot vouch for the result, so the policy must not be
approved. "Check" means a person should look at it beside the PDF. The policies are only
read here, never changed.

Run from the project root:  python -m policy_pipeline.validate [file or folder]
"""
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from policy_pipeline.config import OUTPUT_ROOT
from policy_pipeline.parse import ParsedDocument, parse_files
from policy_pipeline.structure import TITLED, Structured, load_corrections, outline, readings, structure

OUTPUT_DIR = OUTPUT_ROOT / "review"

REFERENCE = re.compile(r"(?i)\b(?:clause|section)s?\s+(\d+(?:\.\d+)*)")
# What is left of the template, such as "[Job title]".
UNFILLED = re.compile(r"\[[^\[\]]*[^\W\d_][^\[\]]*\]")


@dataclass
class Finding:
    page: int
    message: str
    blocks: bool = False  # must be fixed before the policy can be approved


def validate(parsed: ParsedDocument, document: Structured) -> list[Finding]:
    findings = [Finding(**warning) for warning in document.warnings]
    for check in (check_wording, check_tree):
        findings += check(parsed, document)
    for check in (check_unfilled, check_sequence, check_references, check_empty_headings):
        findings += check(document)
    return sorted(findings, key=lambda f: (not f.blocks, f.page))


# --- must fix --------------------------------------------------------------------

def check_wording(parsed: ParsedDocument, document: Structured) -> list[Finding]:
    """Every character of the parsed blocks is in the clauses. parse.py has already
    compared the blocks with the PDF."""
    def count(texts) -> Counter:
        return Counter(c for text in texts for c in text if not c.isspace() and c != "|")

    before = count(b.text for b in parsed.blocks)
    after = count((c.printed_number or "") + c.text for c in document.clauses)
    if before == after:
        return []
    return [Finding(1, f"Building the clauses changed the text: {(before - after).total()} characters"
                       f" lost, {(after - before).total()} added", blocks=True)]


def check_tree(parsed: ParsedDocument, document: Structured) -> list[Finding]:
    findings = []
    page = 1
    if not document.clauses:
        findings.append(Finding(1, "No clauses were found", blocks=True))
    for position, clause in enumerate(document.clauses, 1):
        name = clause.clause_number or clause.text[:40] or f"clause at position {position}"
        if clause.position != position or clause.parent and not 0 < clause.parent < position:
            findings.append(Finding(clause.page_start, f"Broken place in the tree: {name}", blocks=True))
        if not page <= clause.page_start <= clause.page_end <= parsed.pages:
            findings.append(Finding(clause.page_start, f"Pages out of order: {name}", blocks=True))
        if not clause.text.strip() and not TITLED.fullmatch(clause.printed_number or ""):
            findings.append(Finding(clause.page_start, f"Has a number but no text: {name}", blocks=True))
        page = clause.page_start
    return findings


def check_unfilled(document: Structured) -> list[Finding]:
    return [Finding(clause.page_start, f"Text in square brackets is left: {text}", blocks=True)
            for clause in document.clauses for text in dict.fromkeys(UNFILLED.findall(clause.text))]


# --- check beside the PDF --------------------------------------------------------

def check_sequence(document: Structured) -> list[Finding]:
    """A number skipped between two clauses, such as 4.1 and then 4.3, or a) and then c)."""
    findings = []
    last: dict[str, tuple[dict, str]] = {}  # what the number before can mean, and how it is printed
    for clause in document.clauses:
        number = clause.clause_number or ""
        if match := re.fullmatch(r"(.*?)(\d+)", number):
            series, values = match[1], {"number": int(match[2])}
        elif match := re.fullmatch(r"(.*\()([a-zA-Z]+)\)", number):
            series, values = match[1], readings(f"({match[2]})")
        else:
            continue
        before = last.get(series)
        steps = [value - before[0][style] for style, value in values.items() if style in before[0]] if before else []
        if steps and min(steps) > 1:
            findings.append(Finding(clause.page_start, f"Goes from {before[1]} to {number}: check that"
                                                       " nothing between them is missing"))
        last[series] = values, number
    return findings


def check_references(document: Structured) -> list[Finding]:
    numbers = {c.clause_number for c in document.clauses}
    numbers |= {n.split()[1] for n in numbers if n and TITLED.fullmatch(n)}  # 5 for "Article 5"
    return [Finding(c.page_start, f"{c.clause_number or c.text[:40]} refers to clause {number},"
                                  " which is not in this policy")
            for c in document.clauses for number in REFERENCE.findall(c.text) if number not in numbers]


def check_empty_headings(document: Structured) -> list[Finding]:
    parents = {c.parent for c in document.clauses}
    header = next((c.position for c in document.clauses if c.type == "table"), 0)
    return [Finding(c.page_start, f"Heading with nothing under it: {c.clause_number or ''} {c.text}")
            for c in document.clauses if c.type == "section" and c.position not in parents
            and c.position > header and not c.links]


def check_policy_numbers(documents: list[Structured]) -> dict[str, list[Finding]]:
    """Findings by file name. Two files with one policy number would replace each other."""
    files = defaultdict(list)
    for document in documents:
        files[document.policy_number].append(document.source)
    return {source: [Finding(1, f"Policy number {number} is also used by"
                                f" {', '.join(s for s in sources if s != source)}. If they are versions of one policy,"
                                " prepare them one at a time, the older one first", blocks=True)]
            for number, sources in files.items() if number and len(sources) > 1 for source in sources}


# --- the report ------------------------------------------------------------------

def report(document: Structured, findings: list[Finding], more: dict[str, str] | None = None) -> str:
    """`more` is the text of other parts by title, such as what changed since the last version."""
    must_fix = [f for f in findings if f.blocks]
    to_check = [f for f in findings if not f.blocks]
    status = "NOT ready to approve" if must_fix else "Ready for your review"
    lines = [f"# {document.title or document.source}", "", f"**{status}**", "",
             f"- File: {document.source}",
             f"- Policy number: {document.policy_number}",
             f"- Effective from: {document.effective_from}",
             f"- Clauses: {len(document.clauses)}"]

    def section(title: str, items: list[str]) -> None:
        lines.extend(["", f"## {title}", ""] + ([f"- {item}" for item in items] or ["None."]))

    section("Must fix before approval", [f"Page {f.page}: {f.message}" for f in must_fix])
    section("Check beside the PDF", [f"Page {f.page}: {f.message}" for f in to_check])
    for title, text in (more or {}).items():
        lines += ["", f"## {title}", "", text]
    section("Unclear clauses (the chatbot quotes them and refers to HR)", [
        f"{c.clause_number or 'Text'} (page {c.page_start}), \"{c.text[:60]}\": {c.flag_note}"
        for c in document.clauses if c.flag_note])
    section("Corrections", [
        f"{e['printed_number'] or e['text']}: {e['field']} is {e['new_value']}. {e['reason']}"
        f" Approved by {e['approved_by']}."
        for e in load_corrections(document.policy_number)
        if e["field"] != "flag_note" and all(e != u.entry for u in document.unfit)])
    lines += ["", "## Clauses", "", "```text", outline(document).rstrip(), "```"]
    return "\n".join(lines) + "\n"


def review_files(target: Path | None = None, compare=None) -> Iterator[tuple[Path, Structured | None, list[Finding]]]:
    """Check each PDF, print what was found and write its report. The document is None if the file
    is unreadable. `compare` can change the findings and add parts to the report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for file, parsed in parse_files(target):
        document = structure(parsed) if parsed else None
        results.append((file, document, validate(parsed, document) if parsed else []))
    shared = check_policy_numbers([document for _, document, _ in results if document])
    for file, document, findings in results:
        if document:
            findings, more = shared.get(document.source, []) + findings, {}
            if compare and document.policy_number:
                findings, more = compare(file, document, findings)
            (OUTPUT_DIR / f"{file.stem}.md").write_text(report(document, findings, more), encoding="utf-8")
            must_fix = sum(f.blocks for f in findings)
            print(f"{file.name}: {'NOT ready' if must_fix else 'ready for review'},"
                  f" {must_fix} to fix, {len(findings) - must_fix} to check")
            for finding in findings:
                print(f"  {'FIX  ' if finding.blocks else 'check'} page {finding.page}: {finding.message}")
        yield file, document, findings


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    failed = False
    for _, document, findings in review_files():
        failed = failed or document is None or any(f.blocks for f in findings)
    print(f"Reports saved in {OUTPUT_DIR}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
