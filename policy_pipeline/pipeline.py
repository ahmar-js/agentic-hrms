"""Take a policy from PDF to searchable, in two commands with your approval between them.

    python -m policy_pipeline.pipeline prepare "docs/policies/New Policy.pdf"
    python -m policy_pipeline.approve "LA/PC-01" --by "Your Name"
    python -m policy_pipeline.pipeline index

`prepare` parses, structures, checks and compares the policy, writes its review report and saves it
as in review. `index` cuts the approved policies into chunks and embeds those that are new.
"""
import argparse
import sys
from pathlib import Path

from sqlalchemy.exc import OperationalError

from policy_pipeline import chunk, index
from policy_pipeline.changes import compare, show_changes, show_lapsed
from policy_pipeline.config import settings
from policy_pipeline.db import get_session
from policy_pipeline.save import current_org, save_policy
from policy_pipeline.structure import Structured
from policy_pipeline.validate import OUTPUT_DIR, Finding, review_files


def compare_with_approved(file: Path, document: Structured, findings: list[Finding]
                          ) -> tuple[list[Finding], dict[str, str]]:
    """The findings, and two more parts for the report."""
    with get_session() as session:
        result = compare(session, current_org(session), file, document, findings)
    if result.version is not None:
        print(f"{file.name}: {len(result.changes)} changes since version {result.version},"
              f" {len(result.lapsed)} corrections or notes no longer fit")
    return result.findings, {
        "What changed": show_changes(result),
        "Corrections and notes that no longer fit": show_lapsed(result, document.policy_number)}


def prepare(target: Path | None = None) -> bool:
    """True if every file was saved for review."""
    done = True
    for file, document, findings in review_files(target, compare_with_approved):
        if document is None or any(f.blocks for f in findings):
            done = False
            print("  not saved")
            continue
        with get_session() as session:  # one transaction per policy
            print(f"  {save_policy(session, current_org(session), file, document)}")
    print(f"Read the reports in {OUTPUT_DIR}, then approve with policy_pipeline.approve")
    return done


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Prepare a policy for review, or index the approved ones.")
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("prepare", help="PDF to review report, saved as in review").add_argument(
        "path", type=Path, help="a PDF, or a folder with PDFs")
    steps.add_parser("index", help="cut the approved policies into chunks and embed the new ones")
    options = parser.parse_args()
    print(f"Database: {settings.postgres_db}")
    if options.step == "index":
        chunk.main()
        index.main()
        return
    try:
        done = prepare(options.path)
    except OperationalError as error:
        sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")
    sys.exit(not done)


if __name__ == "__main__":
    main()
