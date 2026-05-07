"""SQLAlchemy models for AgentMemory knowledge store."""

from datetime import datetime
from typing import List, Optional
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    ARRAY,
    Index,
)
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import declarative_base, relationship, Mapped, mapped_column
from pgvector.sqlalchemy import Vector

Base = declarative_base()


class Run(Base):
    """Represents a single agent run with its trace data."""

    __tablename__ = "runs"

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    task_description: Mapped[str] = mapped_column(Text, nullable=False)
    task_class: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    
    # Outcome tracking
    outcome: Mapped[str] = mapped_column(String(50), nullable=False)  # success | partial | failure
    failure_reason: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    
    # Performance metrics
    tokens_used: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    
    # Trace data
    tool_calls: Mapped[Optional[dict]] = mapped_column(nullable=True)  # JSON blob
    steps: Mapped[Optional[dict]] = mapped_column(nullable=True)  # JSON blob
    
    # Timestamp
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow, index=True)
    
    # Relationships
    learnings: Mapped[List["Learning"]] = relationship("Learning", back_populates="run", cascade="all, delete-orphan")
    injections: Mapped[List["InjectionLog"]] = relationship("InjectionLog", back_populates="run")

    def __repr__(self) -> str:
        return f"<Run(id={self.id}, task_class={self.task_class}, outcome={self.outcome})>"


class Learning(Base):
    """Extracted learning from an agent run."""

    __tablename__ = "learnings"

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey("runs.id"), nullable=False, index=True)
    
    # Classification
    task_class: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    
    # Extracted content
    what_worked: Mapped[List[str]] = mapped_column(ARRAY(String), nullable=True)
    what_failed: Mapped[List[str]] = mapped_column(ARRAY(String), nullable=True)
    root_cause: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reusable_skill: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    context_signals: Mapped[List[str]] = mapped_column(ARRAY(String), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    
    # Mirrored from run for fast filtering
    outcome: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    
    # Curation status
    promoted: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    archived: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    
    # Tracking
    times_retrieved: Mapped[int] = mapped_column(Integer, default=0)
    times_followed: Mapped[int] = mapped_column(Integer, default=0)
    demotion_count: Mapped[int] = mapped_column(Integer, default=0)
    promotion_count: Mapped[int] = mapped_column(Integer, default=0)
    
    # Embedding for similarity search
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(1536), nullable=True, index=True)
    
    # Timestamp
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow, index=True)
    
    # Relationships
    run: Mapped["Run"] = relationship("Run", back_populates="learnings")
    injection_logs: Mapped[List["InjectionLog"]] = relationship("InjectionLog", back_populates="learning")

    def __repr__(self) -> str:
        return f"<Learning(id={self.id}, task_class={self.task_class}, promoted={self.promoted})>"


class InjectionLog(Base):
    """Tracks when and which learnings were injected into a run."""

    __tablename__ = "injection_logs"

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey("runs.id"), nullable=False, index=True)
    learning_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey("learnings.id"), nullable=False, index=True)
    
    # Similarity score at retrieval time
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    
    # Whether the learning was actually used in the prompt
    was_used: Mapped[bool] = mapped_column(Boolean, default=True)
    
    # Timestamp
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    
    # Relationships
    run: Mapped["Run"] = relationship("Run", back_populates="injections")
    learning: Mapped["Learning"] = relationship("Learning", back_populates="injection_logs")

    def __repr__(self) -> str:
        return f"<InjectionLog(run={self.run_id}, learning={self.learning_id}, score={self.similarity_score})>"


class Book(Base):
    """Versioned "Book" document for a task class."""

    __tablename__ = "books"

    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    task_class: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    
    # Content
    content: Mapped[str] = mapped_column(Text, nullable=False)
    
    # Summary of changes from previous version
    changes_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    
    # Timestamp
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (
        Index('idx_book_task_class_version', 'task_class', 'version', unique=True),
    )

    def __repr__(self) -> str:
        return f"<Book(task_class={self.task_class}, version={self.version})>"
