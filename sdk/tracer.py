"""OpenTelemetry-compatible tracer for agent runs."""

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum

from store.database import get_session
from store.models import Run


class Outcome(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"


class FailureReason(str, Enum):
    LOOP_DETECTED = "loop_detected"
    TOOL_ERROR = "tool_error"
    CONTEXT_LOST = "context_lost"
    HALLUCINATION = "hallucination"
    BUDGET_EXCEEDED = "budget_exceeded"
    UNKNOWN = "unknown"


@dataclass
class ToolCall:
    """Represents a single tool call during agent execution."""
    tool_name: str
    arguments: Dict[str, Any]
    result: Any
    latency_ms: int
    success: bool


@dataclass 
class AgentStep:
    """Represents a single reasoning step by the agent."""
    step_number: int
    reasoning: str
    tokens_used: int
    timestamp: str


@dataclass
class AgentTrace:
    """Complete trace of an agent run."""
    run_id: str
    task_description: str
    task_class: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    steps: List[AgentStep] = field(default_factory=list)
    outcome: str = Outcome.PARTIAL.value
    failure_reason: Optional[str] = None
    tokens_used: int = 0
    latency_ms: int = 0
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert trace to dictionary for storage/LLM processing."""
        return {
            "run_id": self.run_id,
            "task_description": self.task_description,
            "task_class": self.task_class,
            "tool_calls": [asdict(tc) for tc in self.tool_calls],
            "steps": [asdict(s) for s in self.steps],
            "outcome": self.outcome,
            "failure_reason": self.failure_reason,
            "tokens_used": self.tokens_used,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
        }


class AgentTracer:
    """Context manager for tracing agent runs."""
    
    def __init__(self, task_description: str, task_class: str):
        self.task_description = task_description
        self.task_class = task_class
        self.trace: Optional[AgentTrace] = None
        self._start_time: Optional[float] = None
        self._step_counter: int = 0
        self._token_counter: int = 0
        
    def __enter__(self) -> "AgentTracer":
        self._start_time = time.time()
        self.trace = AgentTrace(
            run_id=str(uuid.uuid4()),
            task_description=self.task_description,
            task_class=self.task_class,
        )
        self._step_counter = 0
        self._token_counter = 0
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.trace and self._start_time:
            self.trace.latency_ms = int((time.time() - self._start_time) * 1000)
            self.trace.tokens_used = self._token_counter
            
            # If exception occurred and outcome not set, mark as failure
            if exc_type is not None and self.trace.outcome == Outcome.PARTIAL.value:
                self.trace.outcome = Outcome.FAILURE.value
                self.trace.failure_reason = FailureReason.UNKNOWN.value
            
            # Store the run in database
            self._save_run()
        
        return False  # Don't suppress exceptions
    
    def add_step(self, reasoning: str, tokens: int) -> None:
        """Record an agent reasoning step."""
        if self.trace:
            self._step_counter += 1
            self._token_counter += tokens
            step = AgentStep(
                step_number=self._step_counter,
                reasoning=reasoning,
                tokens_used=tokens,
                timestamp=datetime.utcnow().isoformat(),
            )
            self.trace.steps.append(step)
    
    def add_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any,
        latency_ms: int,
        success: bool,
    ) -> None:
        """Record a tool call."""
        if self.trace:
            tool_call = ToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                latency_ms=latency_ms,
                success=success,
            )
            self.trace.tool_calls.append(tool_call)
    
    def set_outcome(self, outcome: Outcome, failure_reason: Optional[FailureReason] = None) -> None:
        """Set the final outcome of the run."""
        if self.trace:
            self.trace.outcome = outcome.value
            if failure_reason and outcome == Outcome.FAILURE:
                self.trace.failure_reason = failure_reason.value
    
    def _save_run(self) -> None:
        """Persist the run to the database."""
        if not self.trace:
            return
            
        from uuid import UUID
        
        with get_session() as session:
            run = Run(
                id=UUID(self.trace.run_id),
                task_description=self.trace.task_description,
                task_class=self.trace.task_class,
                outcome=self.trace.outcome,
                failure_reason=self.trace.failure_reason,
                tokens_used=self.trace.tokens_used,
                latency_ms=self.trace.latency_ms,
                tool_calls=[asdict(tc) for tc in self.trace.tool_calls],
                steps=[asdict(s) for s in self.trace.steps],
                timestamp=datetime.fromisoformat(self.trace.timestamp),
            )
            session.add(run)


def classify_task(task_description: str) -> str:
    """
    Auto-classify a task description into a task class.
    In production, this would use an LLM. For now, uses simple heuristics.
    """
    task_lower = task_description.lower()
    
    if any(kw in task_lower for kw in ["bug", "fix", "error", "crash", "fail"]):
        return "code_debug"
    elif any(kw in task_lower for kw in ["extract", "parse", "scrape", "read"]):
        return "data_extraction"
    elif any(kw in task_lower for kw in ["api", "endpoint", "request", "http"]):
        return "api_integration"
    elif any(kw in task_lower for kw in ["refactor", "optimize", "clean", "improve"]):
        return "code_refactor"
    elif any(kw in task_lower for kw in ["test", "verify", "validate"]):
        return "testing"
    elif any(kw in task_lower for kw in ["feature", "add", "implement", "create"]):
        return "feature_implementation"
    else:
        return "general"
