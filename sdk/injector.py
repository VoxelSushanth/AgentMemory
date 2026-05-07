"""Context injection formatter for retrieved learnings."""

from typing import List, Tuple, Optional
from uuid import UUID

from store.models import Learning


class ContextInjector:
    """Formats retrieved learnings into context blocks for agent prompts."""
    
    def format_context(
        self,
        retrieved_learnings: List[Tuple[Learning, float]],
        task_class: str,
    ) -> Optional[str]:
        """
        Format retrieved learnings into a context block.
        
        Args:
            retrieved_learnings: List of (Learning, similarity_score) tuples
            task_class: Task class for the current run
            
        Returns:
            Formatted context block string, or None if no learnings to inject
        """
        if not retrieved_learnings:
            return None
        
        # Determine confidence level based on similarity scores and promotion status
        avg_similarity = sum(score for _, score in retrieved_learnings) / len(retrieved_learnings)
        promoted_count = sum(1 for l, _ in retrieved_learnings if l.promoted)
        
        if avg_similarity >= 0.8 and promoted_count >= 2:
            confidence_level = "HIGH"
        elif avg_similarity >= 0.6:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "LOW"
        
        # Collect what works, what to avoid, and reusable skills
        what_works = []
        what_to_avoid = []
        reusable_skills = []
        
        for learning, score in retrieved_learnings:
            if learning.what_worked:
                what_works.extend(learning.what_worked)
            
            if learning.what_failed:
                what_to_avoid.extend(learning.what_failed)
            
            if learning.reusable_skill:
                reusable_skills.append(learning.reusable_skill)
        
        # Build the context block
        lines = [
            "[AgentMemory: Prior Knowledge]",
            f"Based on similar past tasks in '{task_class}', here is what the agent has learned:",
            "",
        ]
        
        if what_works:
            lines.append("WHAT WORKS:")
            for item in set(what_works):  # Deduplicate
                lines.append(f"- {item}")
            lines.append("")
        
        if what_to_avoid:
            lines.append("WHAT TO AVOID:")
            for item in set(what_to_avoid):  # Deduplicate
                lines.append(f"- {item}")
            lines.append("")
        
        if reusable_skills:
            lines.append("REUSABLE SKILLS:")
            for skill in set(reusable_skills):  # Deduplicate
                lines.append(f"- {skill}")
            lines.append("")
        
        lines.append(f"Confidence: {confidence_level}")
        lines.append("[End AgentMemory block]")
        
        return "\n".join(lines)
    
    def format_for_system_prompt(
        self,
        system_prompt: str,
        context_block: Optional[str],
    ) -> str:
        """
        Inject the context block into the system prompt.
        
        Args:
            system_prompt: Original system prompt
            context_block: Formatted context block from format_context()
            
        Returns:
            Combined system prompt with injected context
        """
        if not context_block:
            return system_prompt
        
        # Insert context block at the beginning of the system prompt
        return f"{context_block}\n\n{system_prompt}"


def create_injection_context(
    retrieved_learnings: List[Tuple[Learning, float]],
    task_class: str,
) -> Optional[str]:
    """Convenience function to create an injection context."""
    injector = ContextInjector()
    return injector.format_context(retrieved_learnings, task_class)
