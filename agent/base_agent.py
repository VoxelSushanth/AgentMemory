"""Base LangGraph agent with AgentMemory instrumentation."""

from typing import Any, Dict, List, Optional
from uuid import UUID

from sdk.tracer import AgentTracer, Outcome, FailureReason, classify_task
from sdk.retriever import LearningRetriever
from sdk.injector import ContextInjector


class MemoryAugmentedAgent:
    """
    A base agent class that integrates with AgentMemory for cross-run learning.
    
    Usage:
        agent = MemoryAugmentedAgent(system_prompt="You are a helpful coding assistant.")
        
        # Before running, inject relevant memories
        context = agent.get_memory_context("Fix the bug in the sorting function")
        
        # Run your agent with the augmented prompt
        result = agent.run(task_description, system_prompt + context)
    """
    
    def __init__(
        self,
        system_prompt: str,
        model: str = "claude-sonnet-4-20250514",
        enable_memory: bool = True,
    ):
        """
        Initialize the agent.
        
        Args:
            system_prompt: Base system prompt for the agent
            model: Model to use for completions
            enable_memory: Whether to enable memory injection (can be disabled for A/B testing)
        """
        self.system_prompt = system_prompt
        self.model = model
        self.enable_memory = enable_memory
        
        self.retriever = LearningRetriever() if enable_memory else None
        self.injector = ContextInjector() if enable_memory else None
    
    def get_memory_context(
        self,
        task_description: str,
        task_class: Optional[str] = None,
        top_k: int = 5,
    ) -> Optional[str]:
        """
        Retrieve and format relevant learnings for a task.
        
        Args:
            task_description: Description of the current task
            task_class: Optional task class (auto-classified if not provided)
            top_k: Number of learnings to retrieve
            
        Returns:
            Formatted context block or None if memory is disabled
        """
        if not self.enable_memory:
            return None
        
        if task_class is None:
            task_class = classify_task(task_description)
        
        retrieved = self.retriever.retrieve(
            task_description=task_description,
            task_class=task_class,
            top_k=top_k,
        )
        
        if retrieved:
            return self.injector.format_context(retrieved, task_class)
        
        return None
    
    def augment_prompt(
        self,
        task_description: str,
        custom_prompt: Optional[str] = None,
    ) -> str:
        """
        Get the full prompt with memory injection.
        
        Args:
            task_description: Current task description
            custom_prompt: Optional custom prompt to append
            
        Returns:
            Full prompt string
        """
        parts = []
        
        # Add memory context first
        memory_context = self.get_memory_context(task_description)
        if memory_context:
            parts.append(memory_context)
        
        # Add base system prompt
        parts.append(self.system_prompt)
        
        # Add custom prompt if provided
        if custom_prompt:
            parts.append(custom_prompt)
        
        return "\n\n".join(parts)


def create_agent(
    system_prompt: str,
    enable_memory: bool = True,
) -> MemoryAugmentedAgent:
    """Factory function to create a memory-augmented agent."""
    return MemoryAugmentedAgent(system_prompt, enable_memory=enable_memory)
