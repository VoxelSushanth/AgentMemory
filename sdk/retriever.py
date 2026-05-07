"""Similarity search and retrieval of learnings from the knowledge base."""

from typing import List, Optional, Tuple
from uuid import UUID

import numpy as np
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from store.models import Learning, InjectionLog
from sdk.embedder import Embedder


class LearningRetriever:
    """Retrieves relevant learnings for a given task description."""
    
    def __init__(self, embedding_dim: int = 1536):
        """
        Initialize the retriever.
        
        Args:
            embedding_dim: Dimension of the embedding vectors
        """
        self.embedding_dim = embedding_dim
        self.embedder = Embedder()
    
    def retrieve(
        self,
        task_description: str,
        task_class: Optional[str] = None,
        top_k: int = 5,
        min_confidence: float = 0.6,
        session: Optional[Session] = None,
    ) -> List[Tuple[Learning, float]]:
        """
        Retrieve the most relevant learnings for a task.
        
        Args:
            task_description: Description of the task to find learnings for
            task_class: Optional task class filter
            top_k: Number of learnings to retrieve
            min_confidence: Minimum confidence threshold
            session: Database session (created if not provided)
            
        Returns:
            List of (Learning, similarity_score) tuples, sorted by similarity
        """
        # Generate embedding for the task description
        query_embedding = self.embedder.embed_text(task_description)
        if not query_embedding:
            print("Failed to generate query embedding")
            return []
        
        should_close = False
        if session is None:
            from store.database import get_session
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            # Build the query with filters
            query = session.query(Learning).filter(
                Learning.confidence >= min_confidence,
                Learning.archived == False,
                Learning.embedding.isnot(None),
            )
            
            # Filter by task class if provided
            if task_class:
                query = query.filter(Learning.task_class == task_class)
            
            # Filter: promoted first, then fall back to all
            # We'll do this in two queries and combine
            promoted_query = query.filter(Learning.promoted == True)
            all_query = query
            
            # Get promoted learnings first
            promoted_learnings = promoted_query.all()
            
            # If we have enough promoted learnings, use only those
            if len(promoted_learnings) >= top_k:
                candidates = promoted_learnings
            else:
                # Otherwise, get all qualifying learnings
                candidates = all_query.all()
            
            # Additional filter: outcome != success OR reusable_skill IS NOT NULL
            candidates = [
                l for l in candidates 
                if l.outcome != "success" or l.reusable_skill is not None
            ]
            
            if not candidates:
                return []
            
            # Calculate cosine similarity for each candidate
            query_vector = np.array(query_embedding)
            results = []
            
            for learning in candidates:
                if learning.embedding:
                    learning_vector = np.array(learning.embedding)
                    similarity = self._cosine_similarity(query_vector, learning_vector)
                    results.append((learning, similarity))
            
            # Sort by similarity (descending)
            results.sort(key=lambda x: x[1], reverse=True)
            
            # Return top-k
            return results[:top_k]
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
    
    def log_retrieval(
        self,
        run_id: UUID,
        learning_id: UUID,
        similarity_score: float,
        was_used: bool = True,
        session: Optional[Session] = None,
    ) -> None:
        """
        Log that a learning was retrieved for a run.
        
        Args:
            run_id: ID of the run
            learning_id: ID of the retrieved learning
            similarity_score: Similarity score at retrieval time
            was_used: Whether the learning was actually used in the prompt
            session: Database session
        """
        should_close = False
        if session is None:
            from store.database import get_session
            session_context = get_session()
            session = session_context.__enter__()
            should_close = True
        
        try:
            # Create injection log
            injection_log = InjectionLog(
                run_id=run_id,
                learning_id=learning_id,
                similarity_score=similarity_score,
                was_used=was_used,
            )
            session.add(injection_log)
            
            # Update learning's retrieval count
            learning = session.query(Learning).filter(Learning.id == learning_id).first()
            if learning:
                learning.times_retrieved += 1
                if was_used:
                    learning.times_followed += 1
            
        finally:
            if should_close:
                session_context.__exit__(None, None, None)


def retrieve_learnings(
    task_description: str,
    task_class: Optional[str] = None,
    top_k: int = 5,
) -> List[Tuple[Learning, float]]:
    """Convenience function to retrieve learnings."""
    retriever = LearningRetriever()
    return retriever.retrieve(task_description, task_class, top_k)
