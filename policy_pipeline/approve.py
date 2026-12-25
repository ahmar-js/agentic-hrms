"""Approve policies that were saved and reviewed.

The PDF is read once more. If the result is not exactly what was saved, for example because
a correction was changed since, the approval is refused and the policy has to be saved and
reviewed again. Without --by nothing is approved: it shows what changed since the approved version,
and the corrections and notes that no longer fit. Those are shown again with the approval.

With --notes, the notes on unclear clauses in docs/corrections.json are added to a policy that is
already approved. Nothing else may differ from the approved version. Without --by they are only shown.

Run from the project root:  python -m policy_pipeline.approve "LA/PC-01" [--by "Your Name"]
                            python -m policy_pipeline.approve "LA/PC-01" --notes [--by "Your Name"]
"""
import argparse
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from policy_pipeline.changes import Comparison, compare, show_changes, show_lapsed
from policy_pipeline.config import PROJECT_ROOT
from policy_pipeline.db import get_session
from policy_pipeline.models import AuditLog, Clause, Correction, Policy, PolicyVersion
from policy_pipeline.parse import ParseError, parse_pdf
from policy_pipeline.save import CORRECTION_FIELDS, clause_rows, current_org, file_hash, fitting, saved_rows
from policy_pipeline.structure import Structured, structure
from policy_pipeline.validate import Finding, validate


AGAIN = "Run policy_pipeline.pipeline prepare and review it again"


class NotApproved(Exception):
    """The policy cannot be approved. The message says why."""


def read_policy(file: Path) -> tuple[Structured, list[Finding]]:
    parsed = parse_pdf(file)
    document = structure(parsed)
    return document, validate(parsed, document)


def read_again(session: Session, version: PolicyVersion) -> tuple[Structured, Comparison]:
    """The policy as its file is read now. Refused if the file is not the one that was saved."""
    file = PROJECT_ROOT / version.file_path
    if not file.is_file():
        raise NotApproved(f"The file is no longer there: {version.file_path}")
    if file_hash(file) != version.file_hash:
        raise NotApproved(f"The PDF has changed since it was saved. {AGAIN}")
    try:
        document, findings = read_policy(file)
    except ParseError as error:
        raise NotApproved(f"The PDF could not be read. {error}") from error
    result = compare(session, version.org_id, file, document, findings)
    if must_fix := [f.message for f in result.findings if f.blocks]:
        raise NotApproved(f"It has something that must be fixed: {'; '.join(must_fix)}")
    return document, result


def check_unchanged(session: Session, policy: Policy, version: PolicyVersion) -> Comparison:
    document, result = read_again(session, version)
    saved = session.scalars(select(Correction).where(Correction.version_id == version.id)).all()
    before = {tuple(getattr(c, name) for name in CORRECTION_FIELDS) for c in saved}
    now = {tuple(e[name] for name in CORRECTION_FIELDS) for e in fitting(document)}
    details = (document.policy_number, document.effective_from)
    if (saved_rows(session, version) != clause_rows(document) or before != now
            or details != (policy.policy_number, version.effective_from)):
        raise NotApproved(f"It is no longer what was saved. {AGAIN}")
    policy.title = document.title
    return result


def new_notes(session: Session, org_id: uuid.UUID, policy_number: str
              ) -> tuple[PolicyVersion, Structured, list[tuple[Clause, str | None]]]:
    """The approved version, how it is read now, and each clause whose note is not the same now, with its new note."""
    found = session.execute(
        select(PolicyVersion, Policy).join(Policy, Policy.id == PolicyVersion.policy_id)
        .where(Policy.org_id == org_id, Policy.policy_number == policy_number,
               PolicyVersion.status == "approved", PolicyVersion.effective_to.is_(None))
        .with_for_update()).first()
    if not found:
        raise NotApproved("No approved policy has this number")
    version, policy = found
    document, _ = read_again(session, version)

    def other_corrections(entries: list[dict]) -> set[tuple]:
        return {tuple(e[name] for name in CORRECTION_FIELDS) for e in entries if e["field"] != "flag_note"}

    stored = [{name: getattr(c, name) for name in CORRECTION_FIELDS} for c in session.scalars(
        select(Correction).where(Correction.version_id == version.id))]
    saved, now = saved_rows(session, version), clause_rows(document)
    if ([row[:-1] for row in saved] != [row[:-1] for row in now]  # the note is the last one
            or other_corrections(stored) != other_corrections(fitting(document))
            or (document.policy_number, document.effective_from) != (policy_number, version.effective_from)):
        raise NotApproved("Something other than the notes differs from the approved version")
    clauses = session.scalars(
        select(Clause).where(Clause.version_id == version.id).order_by(Clause.position)).all()
    return version, document, [(clause, c.flag_note) for clause, c in zip(clauses, document.clauses)
                               if clause.flag_note != c.flag_note]


def show_notes(changes: list[tuple[Clause, str | None]]) -> str:
    lines = []
    for clause, note in changes:
        text = clause.text.replace("\n", "\n    ")
        lines += [f"  {clause.clause_number or 'Text'} (page {clause.page_start})", f"    {text}"]
        lines += [f"    Old note: {clause.flag_note}"] if clause.flag_note else []
        lines += [f"    Note: {note or 'removed'}", ""]
    return "\n".join(lines)


def approve_notes(session: Session, org_id: uuid.UUID, policy_number: str, name: str) -> str:
    """Store the notes with the approved version. Returns what was done, in words."""
    if not name.strip():
        raise NotApproved("The name of the person who approves is missing")
    version, document, changes = new_notes(session, org_id, policy_number)
    if not changes:
        return "no new notes"
    details = [{"clause": clause.clause_number, "position": clause.position, "old": clause.flag_note, "new": note}
               for clause, note in changes]
    for clause, note in changes:
        clause.flag_note = note
    session.execute(delete(Correction).where(
        Correction.version_id == version.id, Correction.field == "flag_note"))
    session.add_all(Correction(
        org_id=org_id, version_id=version.id, **{field: entry[field] for field in CORRECTION_FIELDS})
        for entry in fitting(document) if entry["field"] == "flag_note")
    session.add(AuditLog(
        org_id=org_id, actor=name.strip(), action="notes_approved", target_id=version.id,
        details={"policy_number": policy_number, "version": version.version, "notes": details}))
    session.flush()
    return f"{len(changes)} notes approved for version {version.version}"


def find_waiting(session: Session, org_id: uuid.UUID, policy_number: str
                 ) -> tuple[Policy, list[PolicyVersion], PolicyVersion]:
    """The policy, all its versions and the newest one in review."""
    # The lock makes a second approval of the same policy wait for this one.
    policy = session.scalar(select(Policy).where(
        Policy.org_id == org_id, Policy.policy_number == policy_number).with_for_update())
    if not policy:
        raise NotApproved("No saved policy has this number")
    versions = session.scalars(select(PolicyVersion).where(
        PolicyVersion.policy_id == policy.id).order_by(PolicyVersion.version)).all()
    waiting = [v for v in versions if v.status == "in_review"]
    if not waiting:
        raise NotApproved("No version of it is waiting for review")
    return policy, versions, waiting[-1]


def show_waiting(session: Session, org_id: uuid.UUID, policy_number: str) -> str:
    """What the approval is about. Changes nothing."""
    _, _, version = find_waiting(session, org_id, policy_number)
    _, result = read_again(session, version)
    return (f"version {version.version} is not approved yet\n\nWhat changed\n{show_changes(result)}\n\n"
            f"Corrections and notes that no longer fit\n{show_lapsed(result, policy_number)}")


def approve_policy(session: Session, org_id: uuid.UUID, policy_number: str, name: str) -> str:
    """Approve the newest version in review. Returns what was done, in words."""
    if not name.strip():
        raise NotApproved("The name of the person who approves is missing")
    policy, versions, version = find_waiting(session, org_id, policy_number)
    result = check_unchanged(session, policy, version)

    replaced = ""
    for old in versions:
        if old.status == "approved" and old.effective_to is None:
            if version.effective_from <= old.effective_from:
                raise NotApproved(
                    f"Version {version.version} starts on {version.effective_from}, but the approved version"
                    f" {old.version} starts on {old.effective_from}. A new version must start later")
            old.effective_to = version.effective_from - timedelta(days=1)
            replaced = f". Version {old.version} now ends on {old.effective_to}"
    version.status = "approved"
    version.approved_by = name.strip()
    version.approved_at = datetime.now(timezone.utc)
    session.add(AuditLog(
        org_id=org_id, actor=version.approved_by, action="policy_approved", target_id=version.id,
        details={"policy_number": policy.policy_number, "version": version.version,
                 "file_hash": version.file_hash}))
    session.flush()
    lapsed = ("\n\nCorrections and notes that no longer fit\n" + show_lapsed(result, policy_number, False)
              if result.lapsed else "")
    return f"version {version.version} approved, effective from {version.effective_from}{replaced}{lapsed}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Approve policies that were saved and reviewed.")
    parser.add_argument("policy_number", nargs="+", help='as printed in the policy, such as "LA/PC-01"')
    parser.add_argument("--by", help="name of the person who reviewed them. Without it nothing is approved")
    parser.add_argument("--notes", action="store_true",
                        help="only add the notes on unclear clauses to the approved version")
    options = parser.parse_args()
    failed = False
    for number in options.policy_number:
        try:
            with get_session() as session:
                org_id = current_org(session)
                if not options.by and not options.notes:
                    print(f"{number}: {show_waiting(session, org_id, number)}")
                    continue
                if not options.by:
                    *_, changes = new_notes(session, org_id, number)
                    print(f"{number}: {len(changes)} new notes, not approved yet\n{show_notes(changes)}")
                    continue
                action = approve_notes if options.notes else approve_policy
                print(f"{number}: {action(session, org_id, number, options.by)}")
        except NotApproved as reason:
            print(f"{number}: NOT approved. {reason}")
            failed = True
        except OperationalError as error:
            sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
