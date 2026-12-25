"""Score the search on the approved test questions.

Shows how often every correct clause is in the top 5, in the top 10, and in everything that is
found, which includes the results of the rewritten question. Each question is sent to OpenAI.

Run from the project root:  python -m policy_pipeline.score
"""
import json
import sys
from dataclasses import dataclass
from statistics import median

from openai import OpenAIError
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from policy_pipeline.chunk import line, load_clauses
from policy_pipeline.config import OUTPUT_ROOT, PROJECT_ROOT
from policy_pipeline.db import get_session
from policy_pipeline.index import explain, openai_client
from policy_pipeline.models import Policy, PolicyVersion
from policy_pipeline.save import current_org
from policy_pipeline.search import EXTRA, TOP, Result, search
from policy_pipeline.structure import ClauseNode

QUESTIONS_FILE = PROJECT_ROOT / "tests" / "questions.json"
OUTPUT_DIR = OUTPUT_ROOT / "scores"
TOPS = {5: "Top 5", TOP: f"Top {TOP}", TOP + EXTRA: f"Top {TOP} and rewritten question"}

Policies = dict[str, dict[int, ClauseNode]]  # policy number: its clauses by position
Place = tuple[str, int]  # policy number and position of a clause


@dataclass
class Scored:
    id: int
    question: str
    expected: list[list[Place]]  # all are needed; for each, any of its places is enough
    names: list[str]  # the expected clauses in words
    results: list[Result]  # best first
    exact: bool = False  # asks about an exact term or clause number


# --- the questions ---------------------------------------------------------------

def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def load_policies(session: Session) -> Policies:
    rows = session.execute(
        select(PolicyVersion, Policy.policy_number).join(Policy, Policy.id == PolicyVersion.policy_id)
        .where(PolicyVersion.status == "approved", PolicyVersion.org_id == current_org(session))
        .order_by(PolicyVersion.effective_from)).all()  # the newest version of a policy is kept
    return {number: {c.position: c for c in load_clauses(session, version)[0]} for version, number in rows}


def locate(policies: Policies, entry: dict) -> ClauseNode:
    """The clause that an expected entry names. Text without a number is named by the heading
    it is under and its first words."""
    clauses = policies[entry["policy"]]

    def heading(clause: ClauseNode) -> str | None:
        while clause.parent:
            clause = clauses[clause.parent]
            if clause.type == "section":
                return line(clause)
        return None

    if "clause" in entry:
        found = [c for c in clauses.values() if c.clause_number == entry["clause"]]
    else:
        found = [c for c in clauses.values()
                 if c.text.startswith(entry["starts"]) and heading(c) == entry["section"]]
    if len(found) != 1:
        raise ValueError(f"{len(found)} clauses match {entry}")
    return found[0]


# --- scoring ---------------------------------------------------------------------

def places(results: list[Result], related: bool = False) -> set[Place]:
    found = {(r.policy_number, p) for r in results for p in r.positions}
    if related:
        found |= {(r.policy_number, p) for r in results for item in r.related for p in item.positions}
    return found


def missing(scored: Scored, top: int, related: bool = False) -> list[int]:
    """Which of the expected clauses are not in the top results."""
    found = places(scored.results[:top], related)
    return [i for i, any_of in enumerate(scored.expected) if not found.intersection(any_of)]


def rank_of(any_of: list[Place], results: list[Result]) -> int | None:
    return next((i for i, r in enumerate(results, 1) if places([r]).intersection(any_of)), None)


def run(session: Session, client) -> list[Scored]:
    policies, scored = load_policies(session), []
    for item in load_questions():
        expected, names = [], []
        for entry in item["expected"]:
            expected.append([(e["policy"], locate(policies, e).position) for e in [entry, *entry.get("or", [])]])
            names.append(f"{entry['policy']} {entry.get('clause') or entry['section']}")
        scored.append(Scored(item["id"], item["question"], expected, names,
                             search(session, item["question"], client),
                             "group" in item))
    return scored


# --- the report ------------------------------------------------------------------

def share(group: list[Scored], top: int, related: bool = False) -> str:
    right = sum(not missing(s, top, related) for s in group)
    return f"{right} of {len(group)} ({right / len(group):.0%})" if group else "-"


def best_similarity(scored: Scored) -> float:
    return max((r.similarity for r in scored.results), default=0.0)


def limit_table(scored: list[Scored]) -> list[str]:
    """What a limit on the similarity would do: refuse everything below it."""
    answered = sorted(best_similarity(s) for s in scored if s.expected)
    unanswered = sorted(best_similarity(s) for s in scored if not s.expected)
    lines = ["| Best similarity | Lowest | Median | Highest |", "|---|---|---|---|"]
    for name, group in (("Answered by a policy", answered), ("Not answered", unanswered)):
        lines.append(f"| {name} ({len(group)}) | {group[0]:.3f} | {median(group):.3f} | {group[-1]:.3f} |")
    lines += ["", "| Limit | Unanswered questions refused | Answered questions refused by mistake |", "|---|---|---|"]
    for limit in (x / 100 for x in range(30, 61, 5)):
        lines.append(f"| {limit:.2f} | {sum(s < limit for s in unanswered)} of {len(unanswered)}"
                     f" | {sum(s < limit for s in answered)} of {len(answered)} |")
    return lines


def report(scored: list[Scored]) -> str:
    answered = [s for s in scored if s.expected]
    everyday = [s for s in answered if not s.exact]
    groups = {"One clause": [s for s in everyday if len(s.expected) == 1],
              "Several clauses": [s for s in everyday if len(s.expected) > 1],
              "All everyday questions": everyday, "Exact terms and numbers": [s for s in answered if s.exact]}
    lines = ["# Search scores", "", "A question counts only if every correct clause was found.", "",
             "| Questions | " + " | ".join(TOPS.values()) + " | And related clauses |", "|---" * (len(TOPS) + 2) + "|"]
    for name, group in groups.items():
        cells = [share(group, top) for top in TOPS] + [share(group, TOP + EXTRA, related=True)]
        lines.append(f"| {name} ({len(group)}) | {' | '.join(cells)} |")

    lines += ["", f"## Not everything in the top 5", ""]
    for s in answered:
        if not missing(s, 5):
            continue
        lines += [f"**{s.id}. {s.question}**", ""]
        for i in missing(s, 5):
            rank = rank_of(s.expected[i], s.results)
            place = f"rank {rank}" if rank else "not found"
            lines.append(f"- Missing: {s.names[i]} ({place})")
        lines += ["- Found instead:"] + [
            f"  {i}. {r.policy_number} {', '.join(r.clause_numbers)}: {r.text[:90].replace(chr(10), ' / ')}"
            for i, r in enumerate(s.results[:5], 1)] + [""]

    lines += ["## Is a \"not covered in the policies\" limit possible?", "", *limit_table([s for s in scored if not s.exact]),
              "",
              "The questions without an answer:", ""]
    lines += [f"- {best_similarity(s):.3f} {s.question} Nearest: {s.results[0].heading_path}"
              for s in scored if not s.expected]
    return "\n".join(lines) + "\n"


def as_data(scored: list[Scored]) -> list[dict]:
    return [{
        "id": s.id, "question": s.question, "answered_by_policy": bool(s.expected),
        "best_similarity": round(best_similarity(s), 4),
        "ranks": [{"clause": name, "rank": rank_of(any_of, s.results)}
                  for name, any_of in zip(s.names, s.expected)]} for s in scored]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        with get_session() as session:
            scored = run(session, openai_client())
    except OpenAIError as error:
        sys.exit(explain(error))
    except OperationalError as error:
        sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = report(scored)
    (OUTPUT_DIR / "scores.md").write_text(text, encoding="utf-8")
    (OUTPUT_DIR / "scores.json").write_text(
        json.dumps(as_data(scored), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{text}\nSaved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
