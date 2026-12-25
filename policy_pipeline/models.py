"""Database tables.

Foreign keys include org_id (or version_id), so PostgreSQL itself refuses to
link a row to another organisation's policy or another version's clause.
"""
import uuid
from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint,
    Index, Integer, Text, UniqueConstraint, func, text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from policy_pipeline.config import EMBEDDING_DIMENSIONS


class Base(DeclarativeBase):
    type_annotation_map = {str: Text, datetime: DateTime(timezone=True)}

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, default=uuid.uuid4,
        server_default=text("gen_random_uuid()"), sort_order=-2,
    )
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), sort_order=99)


class OrgMixin:
    org_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id"), index=True, sort_order=-1
    )


class Organization(Base):
    __tablename__ = "organizations"

    slug: Mapped[str] = mapped_column(unique=True)
    name: Mapped[str]
    status: Mapped[str] = mapped_column(server_default="active")

    __table_args__ = (
        CheckConstraint("status IN ('active', 'inactive')", name="ck_organizations_status"),
    )


class Policy(OrgMixin, Base):
    __tablename__ = "policies"

    policy_number: Mapped[str]
    title: Mapped[str]
    category: Mapped[str | None]

    __table_args__ = (
        UniqueConstraint("org_id", "policy_number"),
        UniqueConstraint("id", "org_id"),  # target of the composite foreign key
    )


class PolicyVersion(OrgMixin, Base):
    """One uploaded file."""
    __tablename__ = "policy_versions"

    policy_id: Mapped[uuid.UUID]
    version: Mapped[int]
    file_path: Mapped[str]
    file_hash: Mapped[str]
    effective_from: Mapped[date | None]
    effective_to: Mapped[date | None]
    status: Mapped[str] = mapped_column(server_default="uploaded")
    approved_by: Mapped[str | None]
    approved_at: Mapped[datetime | None]

    __table_args__ = (
        ForeignKeyConstraint(["policy_id", "org_id"], ["policies.id", "policies.org_id"]),
        UniqueConstraint("policy_id", "version"),
        UniqueConstraint("org_id", "file_hash"),  # the same file is never loaded twice
        UniqueConstraint("id", "org_id"),
        CheckConstraint(
            "status IN ('uploaded', 'parsed', 'in_review', 'approved', 'rejected', 'failed')",
            name="ck_policy_versions_status",
        ),
        CheckConstraint("effective_to >= effective_from", name="ck_policy_versions_dates"),
        CheckConstraint(
            "status <> 'approved' OR (approved_by IS NOT NULL AND approved_at IS NOT NULL"
            " AND effective_from IS NOT NULL)",
            name="ck_policy_versions_approval",
        ),
    )


class Clause(OrgMixin, Base):
    """The parsed policy, word for word. Chunks are built from this."""
    __tablename__ = "clauses"

    version_id: Mapped[uuid.UUID]
    parent_id: Mapped[uuid.UUID | None]
    position: Mapped[int]  # reading order within the document
    clause_number: Mapped[str | None]  # corrected number, used in citations
    printed_number: Mapped[str | None]  # number exactly as printed in the file
    type: Mapped[str]
    text: Mapped[str]
    page_start: Mapped[int]
    page_end: Mapped[int]
    links: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")
    flag_note: Mapped[str | None]  # why this clause is unclear, if it is

    __table_args__ = (
        ForeignKeyConstraint(
            ["version_id", "org_id"], ["policy_versions.id", "policy_versions.org_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["parent_id", "version_id"], ["clauses.id", "clauses.version_id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("id", "version_id"),
        UniqueConstraint("version_id", "position"),
        Index("ix_clauses_parent_id", "parent_id"),
        CheckConstraint(
            "type IN ('section', 'clause', 'definition', 'paragraph', 'table', 'faq')",
            name="ck_clauses_type",
        ),
        CheckConstraint("page_end >= page_start", name="ck_clauses_pages"),
    )


class Chunk(OrgMixin, Base):
    """What the RAG searches."""
    __tablename__ = "chunks"

    version_id: Mapped[uuid.UUID]
    clause_id: Mapped[uuid.UUID]  # the clause, or the heading of a grouped chunk
    position: Mapped[int]
    clause_positions: Mapped[list[int]] = mapped_column(ARRAY(Integer))  # every clause in the chunk
    clause_numbers: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")
    heading_path: Mapped[str]
    content: Mapped[str]
    content_hash: Mapped[str]  # unchanged hash = reuse the old embedding
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
    embedding_model: Mapped[str | None]

    __table_args__ = (
        ForeignKeyConstraint(
            ["version_id", "org_id"], ["policy_versions.id", "policy_versions.org_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["clause_id", "version_id"], ["clauses.id", "clauses.version_id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("version_id", "position"),
        Index("ix_chunks_clause_id", "clause_id"),
        Index("ix_chunks_content_hash", "org_id", "content_hash"),
        CheckConstraint(
            "(embedding IS NULL) = (embedding_model IS NULL)", name="ck_chunks_embedding_model"
        ),
    )


class Correction(OrgMixin, Base):
    """A manual fix, applied again each time the file is parsed.

    It finds its clause by printed number and text hash, not by clause id,
    because parsing a file again replaces the clause rows.
    """
    __tablename__ = "corrections"

    version_id: Mapped[uuid.UUID]
    printed_number: Mapped[str | None]
    text_hash: Mapped[str]  # tells apart two clauses printed with the same number
    field: Mapped[str]
    old_value: Mapped[str | None]
    new_value: Mapped[str]
    reason: Mapped[str]
    approved_by: Mapped[str]

    __table_args__ = (
        ForeignKeyConstraint(
            ["version_id", "org_id"], ["policy_versions.id", "policy_versions.org_id"]
        ),
        UniqueConstraint("version_id", "text_hash", "field"),
    )


class AuditLog(OrgMixin, Base):
    __tablename__ = "audit_log"

    actor: Mapped[str]
    action: Mapped[str]
    target_id: Mapped[uuid.UUID | None]
    details: Mapped[dict] = mapped_column(JSONB, server_default="{}")
