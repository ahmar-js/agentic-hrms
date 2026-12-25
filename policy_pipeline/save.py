"""Save the parsed policies in the database, to be reviewed and then approved.

A file is one version of its policy. Saving the same file again replaces what was saved,
unless it is approved: an approved version is never changed. A policy with anything under
"Must fix" in its report is not saved. The command is in pipeline.py.
"""
import hashlib
import sys
import uuid
from pathlib import Path

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from policy_pipeline.config import PROJECT_ROOT, settings
from policy_pipeline.models import AuditLog, Clause, Correction, Organization, Policy, PolicyVersion
from policy_pipeline.structure import Structured, load_corrections

CORRECTION_FIELDS = ("printed_number", "text_hash", "field", "old_value", "new_value", "reason",
                     "approved_by")


def current_org(session: Session) -> uuid.UUID:
    org_id = session.scalar(select(Organization.id).where(Organization.slug == settings.org_slug))
    return org_id or sys.exit("The organisation is not in the database. Run policy_pipeline.setup_db first.")


def file_hash(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def fitting(document: Structured) -> list[dict]:
    """The corrections that were applied, without those that only fit another version."""
    return [e for e in load_corrections(document.policy_number) if all(e != u.entry for u in document.unfit)]


def clause_rows(document: Structured) -> list[tuple]:
    """Everything that is stored about each clause, with the position of its parent."""
    return [(c.position, c.parent, c.type, c.clause_number, c.printed_number, c.text,
             c.page_start, c.page_end, list(c.links), c.flag_note) for c in document.clauses]


def saved_rows(session: Session, version: PolicyVersion) -> list[tuple]:
    clauses = session.scalars(
        select(Clause).where(Clause.version_id == version.id).order_by(Clause.position)).all()
    positions = {c.id: c.position for c in clauses}
    return [(c.position, positions.get(c.parent_id), c.type, c.clause_number, c.printed_number, c.text,
             c.page_start, c.page_end, list(c.links), c.flag_note) for c in clauses]


def save_policy(session: Session, org_id: uuid.UUID, file: Path, document: Structured) -> str:
    """Returns what was done, in words."""
    digest = file_hash(file)
    version = session.scalar(select(PolicyVersion).where(
        PolicyVersion.org_id == org_id, PolicyVersion.file_hash == digest))
    if version and version.status == "approved":
        same = saved_rows(session, version) == clause_rows(document)
        return (f"version {version.version} is already approved, nothing changed" if same else
                f"version {version.version} is approved and was left as it is, but this file is now"
                " read differently")

    policy = session.scalar(select(Policy).where(
        Policy.org_id == org_id, Policy.policy_number == document.policy_number))
    if not policy:
        policy = Policy(org_id=org_id, policy_number=document.policy_number, title=document.title)
        session.add(policy)
        session.flush()

    if not version or version.policy_id != policy.id:
        last = session.scalar(select(func.max(PolicyVersion.version)).where(
            PolicyVersion.policy_id == policy.id)) or 0
        version = version or PolicyVersion(org_id=org_id, file_hash=digest)
        version.policy_id, version.version = policy.id, last + 1
    else:
        session.execute(delete(Clause).where(Clause.version_id == version.id))
        session.execute(delete(Correction).where(Correction.version_id == version.id))
    file = file.resolve()
    version.file_path = (file.relative_to(PROJECT_ROOT) if file.is_relative_to(PROJECT_ROOT) else file).as_posix()
    version.effective_from = document.effective_from
    version.status = "in_review"
    session.add(version)
    session.flush()

    ids = {c.position: uuid.uuid4() for c in document.clauses}
    session.add_all(Clause(
        id=ids[c.position], org_id=org_id, version_id=version.id, parent_id=ids.get(c.parent),
        position=c.position, clause_number=c.clause_number, printed_number=c.printed_number,
        type=c.type, text=c.text, page_start=c.page_start, page_end=c.page_end, links=c.links,
        flag_note=c.flag_note) for c in document.clauses)
    session.add_all(Correction(
        org_id=org_id, version_id=version.id, **{name: entry[name] for name in CORRECTION_FIELDS})
        for entry in fitting(document))
    session.add(AuditLog(
        org_id=org_id, actor="pipeline", action="policy_saved", target_id=version.id,
        details={"policy_number": policy.policy_number, "version": version.version, "file_hash": digest}))
    session.flush()
    return f"saved as version {version.version}, in review ({len(document.clauses)} clauses)"
