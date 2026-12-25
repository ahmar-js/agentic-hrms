"""Answer all the test questions and save them in one file to read.

Questions that no policy answers, that depend on an unclear clause, or that are marked "repeat" are
asked three times, because the LLM can answer differently each time.

Run from the project root:  python -m policy_pipeline.review_answers
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from openai import OpenAIError
from sqlalchemy.exc import OperationalError

from policy_pipeline.answer import Answer, AnswerError, answer, show
from policy_pipeline.config import OUTPUT_ROOT, settings
from policy_pipeline.db import get_session
from policy_pipeline.index import explain, openai_client
from policy_pipeline.score import Place, load_policies, load_questions, locate

OUTPUT_DIR = OUTPUT_ROOT / "answers"
RUNS = 3
AT_ONCE = 6


@dataclass
class Reviewed:
    id: int
    question: str
    expected: list[list[Place]]  # all are needed; for each, any of its places is enough
    names: list[str]
    unclear: bool  # should be sent to HR
    runs: list[Answer | str]  # or why the answer was not shown
    repeat: bool = False


def status(run: Answer | str) -> str:
    return "not shown" if isinstance(run, str) else run.status


def not_cited(item: Reviewed) -> list[str]:
    """The expected clauses that the first answer does not cite."""
    first = item.runs[0]
    cited = set() if isinstance(first, str) else {(c.policy_number, c.part.position) for c in first.citations}
    return [name for name, any_of in zip(item.names, item.expected) if not cited.intersection(any_of)]


def ask(client, question: str) -> Answer | str:
    try:
        with get_session() as session:
            return answer(session, question, client)
    except AnswerError as error:
        return str(error)


def run() -> list[Reviewed]:
    client, items = openai_client(), []
    with get_session() as session:
        policies = load_policies(session)
    for q in load_questions():
        expected = [[(e["policy"], locate(policies, e).position) for e in [entry, *entry.get("or", [])]]
                    for entry in q["expected"]]
        names = [f"{e['policy']} {e.get('clause') or e['section']}" for e in q["expected"]]
        items.append(Reviewed(q["id"], q["question"], expected, names, q.get("unclear", False), [],
                              q.get("repeat", False)))
    todo = [item for item in items for _ in range(RUNS if item.unclear or item.repeat or not item.expected else 1)]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for item, result in zip(todo, pool.map(lambda item: ask(client, item.question), todo)):
            item.runs.append(result)
    return items


def report(items: list[Reviewed]) -> str:
    def ids(group) -> str:
        return ", ".join(str(i.id) for i in group) or "none"

    covered = [i for i in items if i.expected]
    unanswerable = [i for i in items if not i.expected]
    unclear = [i for i in items if i.unclear]
    right = [i for i in covered if not not_cited(i)]
    refused = [i for i in unanswerable if all(status(r) == "not_covered" for r in i.runs)]
    to_hr = [i for i in unclear if all(status(r) == "unclear" for r in i.runs)]

    def first(name, group):
        return ids(i for i in group if status(i.runs[0]) == name)

    lines = [
        "# Answers to review", "", f"Model: {settings.answer_model}", "",
        "| Check | Result | Not right |", "|---|---|---|",
        f"| Cites every correct clause | {len(right)} of {len(covered)} | {ids(i for i in covered if not_cited(i))} |",
        f"| No policy answers it: refused in every run | {len(refused)} of {len(unanswerable)}"
        f" | {ids(i for i in unanswerable if i not in refused)} |",
        f"| Depends on an unclear clause: sent to HR in every run | {len(to_hr)} of {len(unclear)}"
        f" | {ids(i for i in unclear if i not in to_hr)} |", "",
        f"- Status changed between the runs: {ids(i for i in items if len({status(r) for r in i.runs}) > 1)}",
        f"- Other questions sent to HR as unclear: {first('unclear', [i for i in items if not i.unclear])}",
        f"- Answered only partly: {first('partly', items)}",
        f"- Refused, but a policy answers it: {first('not_covered', covered)}",
        f"- Not shown, because a check failed: {ids(i for i in items if any(isinstance(r, str) for r in i.runs))}", ""]
    for item in items:
        lines += [f"## {item.id}. {item.question}", ""]
        first_run = item.runs[0]
        lines += [f"Not shown, because {first_run}" if isinstance(first_run, str) else show(first_run), ""]
        if len(item.runs) > 1:
            lines += [f"Status in {len(item.runs)} runs: {', '.join(status(r) for r in item.runs)}", ""]
            for number, other in enumerate(item.runs[1:], 2):
                text = other if isinstance(other, str) else other.answer
                lines += [f"Run {number}: {text}", ""]
        expected = ", ".join(item.names) or "none, no policy answers it"
        missing = not_cited(item)
        lines += [f"*Expected: {expected}*" + (f" **Not cited: {', '.join(missing)}**" if missing else ""), ""]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        items = run()
    except OpenAIError as error:
        sys.exit(explain(error))
    except OperationalError as error:
        sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = report(items)
    (OUTPUT_DIR / "answers.md").write_text(text, encoding="utf-8")
    (OUTPUT_DIR / "answers.json").write_text(
        json.dumps([asdict(i) for i in items], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{text[:text.index('## ')]}\nSaved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
