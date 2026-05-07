"""The Book generator - creates versioned, human-readable learning summaries."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from store.models import Learning, Book
from store.database import get_session


BOOK_GENERATION_PROMPT = """You are a technical writer summarizing what an AI agent has learned.
Given the full learning history for task class "{task_class}", write:

1. A plain-English summary of recurring failure patterns
2. A plain-English summary of what consistently works
3. A ranked list of promoted reusable skills
4. An honest assessment: what the agent still cannot reliably do

Be specific. Cite run counts and outcome percentages. No vague generalities.

Learning data:
{learnings_json}
"""


class BookGenerator:
    """Generates and manages versioned "Book" documents."""
    
    def __init__(self, books_dir: str = "books"):
        """
        Initialize the book generator.
        
        Args:
            books_dir: Directory to store book versions
        """
        self.books_dir = Path(books_dir)
        self.books_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_book(
        self,
        task_class: str,
        session: Optional[Session] = None,
        use_llm: bool = False,
    ) -> Book:
        """
        Generate a new Book version for a task class.
        
        Args:
            task_class: Task class to generate book for
            session: Database session
            use_llm: Whether to use LLM for generation (requires API key)
            
        Returns:
            Generated Book record
        """
        should_close = False
        if session is None:
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            # Get all learnings for this task class
            learnings = session.query(Learning).filter(
                Learning.task_class == task_class,
                Learning.archived == False,
            ).all()
            
            if not learnings:
                raise ValueError(f"No learnings found for task class '{task_class}'")
            
            # Determine next version number
            last_book = session.query(Book).filter(
                Book.task_class == task_class
            ).order_by(Book.version.desc()).first()
            
            next_version = 1 if not last_book else last_book.version + 1
            
            # Get previous content for diff
            previous_content = last_book.content if last_book else None
            
            # Generate the book content
            if use_llm:
                content = self._generate_with_llm(task_class, learnings)
            else:
                content = self._generate_rule_based(task_class, learnings)
            
            # Generate changes summary
            changes_summary = self._summarize_changes(
                previous_content, content, learnings, next_version
            )
            
            # Create Book record
            book = Book(
                task_class=task_class,
                version=next_version,
                content=content,
                changes_summary=changes_summary,
            )
            session.add(book)
            
            # Also save to file system
            self._save_to_file(task_class, next_version, content)
            
            return book
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)
    
    def _generate_rule_based(self, task_class: str, learnings: List[Learning]) -> str:
        """Generate book content using rule-based templates."""
        lines = [
            f"# The Book: {task_class}",
            "",
            f"Generated: {datetime.utcnow().isoformat()}",
            f"Total Learnings Analyzed: {len(learnings)}",
            "",
            "---",
            "",
        ]
        
        # Calculate statistics
        total_runs = len(learnings)
        success_count = sum(1 for l in l.outcome == "success")
        failure_count = sum(1 for l in l.outcome == "failure")
        partial_count = total_runs - success_count - failure_count
        promoted_count = sum(1 for l in l.promoted)
        
        # Section 1: Recurring Failure Patterns
        lines.append("## 1. Recurring Failure Patterns")
        lines.append("")
        
        failure_learnings = [l for l in learnings if l.outcome == "failure" and l.what_failed]
        if failure_learnings:
            # Aggregate common failure themes
            all_failures = []
            for l in failure_learnings:
                all_failures.extend(l.what_failed or [])
            
            # Count occurrences
            failure_counts = {}
            for f in all_failures:
                failure_counts[f] = failure_counts.get(f, 0) + 1
            
            # Sort by frequency
            sorted_failures = sorted(failure_counts.items(), key=lambda x: x[1], reverse=True)
            
            lines.append(f"**Failure rate: {failure_count}/{total_runs} ({failure_count/total_runs*100:.1f}%)**")
            lines.append("")
            lines.append("Most common failure patterns:")
            lines.append("")
            
            for i, (pattern, count) in enumerate(sorted_failures[:5], 1):
                lines.append(f"{i}. **{pattern}** (observed {count} times)")
        else:
            lines.append("No significant failure patterns identified.")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        
        # Section 2: What Consistently Works
        lines.append("## 2. What Consistently Works")
        lines.append("")
        
        success_learnings = [l for l in learnings if l.what_worked]
        if success_learnings:
            all_successes = []
            for l in success_learnings:
                all_successes.extend(l.what_worked or [])
            
            success_counts = {}
            for s in all_successes:
                success_counts[s] = success_counts.get(s, 0) + 1
            
            sorted_successes = sorted(success_counts.items(), key=lambda x: x[1], reverse=True)
            
            lines.append(f"**Success rate: {success_count}/{total_runs} ({success_count/total_runs*100:.1f}%)**")
            lines.append("")
            lines.append("Most effective patterns:")
            lines.append("")
            
            for i, (pattern, count) in enumerate(sorted_successes[:5], 1):
                lines.append(f"{i}. **{pattern}** (observed {count} times)")
        else:
            lines.append("No consistent success patterns identified yet.")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        
        # Section 3: Promoted Reusable Skills
        lines.append("## 3. Promoted Reusable Skills")
        lines.append("")
        
        promoted_skills = [l for l in learnings if l.promoted and l.reusable_skill]
        if promoted_skills:
            lines.append(f"**{promoted_count} learnings have been promoted** based on repeated successful application.")
            lines.append("")
            lines.append("Ranked by promotion confidence:")
            lines.append("")
            
            # Sort by promotion count then confidence
            sorted_skills = sorted(
                promoted_skills,
                key=lambda l: (l.promotion_count, l.confidence),
                reverse=True
            )
            
            for i, learning in enumerate(sorted_skills, 1):
                lines.append(f"{i}. **{learning.reusable_skill}**")
                lines.append(f"   - Promotion count: {learning.promotion_count}")
                lines.append(f"   - Confidence: {learning.confidence:.2f}")
                lines.append("")
        else:
            lines.append("No skills have been promoted yet. Skills are promoted after successful application in 3+ runs.")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        
        # Section 4: Honest Assessment
        lines.append("## 4. Honest Assessment: What the Agent Still Cannot Reliably Do")
        lines.append("")
        
        # Identify gaps
        archived_count = sum(1 for l in learnings if l.archived)
        low_confidence = [l for l in learnings if l.confidence < 0.6]
        
        if archived_count > 0:
            lines.append(f"- **{archived_count} learnings have been archived** as unreliable or counterproductive")
        
        if low_confidence:
            lines.append(f"- **{len(low_confidence)}/{total_runs} runs produced low-confidence learnings**, indicating uncertainty in these scenarios")
        
        if failure_count > success_count:
            lines.append(f"- **Overall failure rate exceeds success rate**. This task class needs more work.")
        
        # Check for specific unresolved issues
        unresolved = [l for l in learnings if l.outcome == "failure" and not l.archived]
        if unresolved:
            root_causes = set(l.root_cause for l in unresolved if l.root_cause)
            if root_causes:
                lines.append("")
                lines.append("Unresolved root causes:")
                for cause in list(root_causes)[:3]:
                    lines.append(f"- {cause}")
        
        if not (archived_count or low_confidence or unresolved):
            lines.append("The agent has demonstrated reliable performance on this task class with no major unresolved issues.")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("*This Book is automatically generated and versioned by AgentMemory.*")
        
        return "\n".join(lines)
    
    def _generate_with_llm(self, task_class: str, learnings: List[Learning]) -> str:
        """Generate book content using an LLM."""
        # For now, fall back to rule-based
        # In production, this would call the LLM API
        print("LLM generation requested but not configured. Using rule-based generation.")
        return self._generate_rule_based(task_class, learnings)
    
    def _summarize_changes(
        self,
        previous_content: Optional[str],
        new_content: str,
        learnings: List[Learning],
        version: int,
    ) -> str:
        """Generate a summary of changes from the previous version."""
        if not previous_content:
            return f"Initial version created with {len(learnings)} learnings."
        
        # Simple diff analysis
        new_promoted = sum(1 for l in learnings if l.promoted and l.promotion_count == version - 1)
        new_archived = sum(1 for l in learnings if l.archived)
        
        changes = []
        if new_promoted > 0:
            changes.append(f"{new_promoted} new skills promoted")
        if new_archived > 0:
            changes.append(f"{new_archived} learnings archived")
        
        if changes:
            return "Updates: " + ", ".join(changes)
        else:
            return "Periodic regeneration with updated statistics."
    
    def _save_to_file(self, task_class: str, version: int, content: str) -> None:
        """Save book to file system."""
        task_dir = self.books_dir / task_class
        task_dir.mkdir(parents=True, exist_ok=True)
        
        # Save versioned file
        version_file = task_dir / f"v{version:03d}.md"
        version_file.write_text(content)
        
        # Update latest symlink
        latest_file = task_dir / "latest.md"
        if latest_file.exists() or latest_file.is_symlink():
            latest_file.unlink()
        latest_file.symlink_to(version_file.name)
    
    def get_book(
        self,
        task_class: str,
        version: Optional[int] = None,
        session: Optional[Session] = None,
    ) -> Optional[Book]:
        """
        Retrieve a book by task class and version.
        
        Args:
            task_class: Task class
            version: Version number (latest if None)
            session: Database session
            
        Returns:
            Book record or None
        """
        should_close = False
        if session is None:
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            query = session.query(Book).filter(Book.task_class == task_class)
            
            if version:
                return query.filter(Book.version == version).first()
            else:
                return query.order_by(Book.version.desc()).first()
        
        finally:
            if should_close:
                session_context.__exit__(None, None, None)
    
    def get_all_books(self, session: Optional[Session] = None) -> List[Book]:
        """Get all books grouped by task class."""
        should_close = False
        if session is None:
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            # Get latest version of each task class
            subquery = session.query(
                Book.task_class,
                func.max(Book.version).label('max_version')
            ).group_by(Book.task_class).subquery()
            
            return session.query(Book).join(
                subquery,
                (Book.task_class == subquery.c.task_class) &
                (Book.version == subquery.c.max_version)
            ).all()
        
        finally:
            if should_close:
                session_context.__exit__(None, None, None)


def generate_book(task_class: str) -> Book:
    """Convenience function to generate a book."""
    generator = BookGenerator()
    return generator.generate_book(task_class)
