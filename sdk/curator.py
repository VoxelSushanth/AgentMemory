"""Knowledge curation: promotion, demotion, and archival of learnings."""

from typing import List, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from store.models import Learning, InjectionLog, Run


class KnowledgeCurator:
    """Manages the curation lifecycle of learnings."""
    
    # Thresholds for curation decisions
    PROMOTION_THRESHOLD = 3  # Times retrieved + successful outcome
    DEMOTION_THRESHOLD = 2   # Times retrieved + failed outcome
    ARCHIVE_THRESHOLD = 3    # Demotion count to archive
    
    def evaluate_and_curate(
        self,
        run_id: UUID,
        session: Optional[Session] = None,
    ) -> dict:
        """
        Evaluate all learnings that were injected into a completed run
        and update their curation status.
        
        Args:
            run_id: ID of the completed run
            session: Database session
            
        Returns:
            Dictionary with counts of promoted, demoted, archived learnings
        """
        should_close = False
        if session is None:
            from store.database import get_session
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            # Get the run outcome
            run = session.query(Run).filter(Run.id == run_id).first()
            if not run:
                return {"promoted": 0, "demoted": 0, "archived": 0}
            
            run_succeeded = run.outcome == "success"
            
            # Get all learnings that were injected into this run
            injection_logs = session.query(InjectionLog).filter(
                InjectionLog.run_id == run_id
            ).all()
            
            results = {"promoted": 0, "demoted": 0, "archived": 0}
            
            for log in injection_logs:
                learning = session.query(Learning).filter(
                    Learning.id == log.learning_id
                ).first()
                
                if not learning:
                    continue
                
                # Update counters based on outcome
                if run_succeeded:
                    learning.promotion_count += 1
                    
                    # Check for promotion
                    if (learning.promotion_count >= self.PROMOTION_THRESHOLD 
                        and not learning.promoted):
                        learning.promoted = True
                        results["promoted"] += 1
                        print(f"Promoted learning {learning.id} (promotion_count={learning.promotion_count})")
                else:
                    learning.demotion_count += 1
                    
                    # Check for demotion
                    if learning.demotion_count >= self.DEMOTION_THRESHOLD:
                        # Check for archival
                        if learning.demotion_count >= self.ARCHIVE_THRESHOLD:
                            if not learning.archived:
                                learning.archived = True
                                learning.promoted = False  # Remove promotion if archived
                                results["archived"] += 1
                                print(f"Archived learning {learning.id} (demotion_count={learning.demotion_count})")
                        elif not learning.archived:
                            results["demoted"] += 1
                            print(f"Demoted learning {learning.id} (demotion_count={learning.demotion_count})")
            
            return results
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)
    
    def promote_learning(
        self,
        learning_id: UUID,
        session: Optional[Session] = None,
    ) -> bool:
        """
        Manually promote a learning.
        
        Args:
            learning_id: ID of the learning to promote
            session: Database session
            
        Returns:
            True if promotion was successful
        """
        should_close = False
        if session is None:
            from store.database import get_session
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            learning = session.query(Learning).filter(Learning.id == learning_id).first()
            if not learning:
                return False
            
            learning.promoted = True
            learning.promotion_count += 1
            return True
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)
    
    def demote_learning(
        self,
        learning_id: UUID,
        session: Optional[Session] = None,
    ) -> bool:
        """
        Manually demote a learning.
        
        Args:
            learning_id: ID of the learning to demote
            session: Database session
            
        Returns:
            True if demotion was successful
        """
        should_close = False
        if session is None:
            from store.database import get_session
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            learning = session.query(Learning).filter(Learning.id == learning_id).first()
            if not learning:
                return False
            
            learning.demotion_count += 1
            
            # Auto-archive if threshold reached
            if learning.demotion_count >= self.ARCHIVE_THRESHOLD:
                learning.archived = True
                learning.promoted = False
            
            return True
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)
    
    def archive_learning(
        self,
        learning_id: UUID,
        session: Optional[Session] = None,
    ) -> bool:
        """
        Manually archive a learning.
        
        Args:
            learning_id: ID of the learning to archive
            session: Database session
            
        Returns:
            True if archival was successful
        """
        should_close = False
        if session is None:
            from store.database import get_session
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            learning = session.query(Learning).filter(Learning.id == learning_id).first()
            if not learning:
                return False
            
            learning.archived = True
            learning.promoted = False
            return True
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)
    
    def get_curation_stats(self, session: Optional[Session] = None) -> dict:
        """
        Get statistics about the knowledge base curation state.
        
        Returns:
            Dictionary with counts of total, promoted, archived learnings
        """
        should_close = False
        if session is None:
            from store.database import get_session
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            total = session.query(func.count(Learning.id)).scalar()
            promoted = session.query(func.count(Learning.id)).filter(
                Learning.promoted == True
            ).scalar()
            archived = session.query(func.count(Learning.id)).filter(
                Learning.archived == True
            ).scalar()
            
            return {
                "total": total or 0,
                "promoted": promoted or 0,
                "archived": archived or 0,
                "active": (total or 0) - (archived or 0),
            }
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)


def curate_after_run(run_id: UUID) -> dict:
    """Convenience function to run curation after a run completes."""
    curator = KnowledgeCurator()
    return curator.evaluate_and_curate(run_id)
