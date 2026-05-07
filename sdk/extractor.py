"""Post-run LLM extraction of learnings from agent traces."""

import json
import os
from typing import Any, Dict, List, Optional
from uuid import UUID

import openai
from store.database import get_session
from store.models import Learning, Run


EXTRACTION_PROMPT = """You are an agent improvement analyst. Given a raw agent trace, extract structured learnings.
Output ONLY valid JSON. No preamble.

Schema:
{
  "what_worked": [string],          // specific actions or patterns that led toward success
  "what_failed": [string],          // specific actions or patterns that caused failures or loops
  "root_cause": string,             // one sentence: why did this run fail or partially succeed
  "reusable_skill": string | null,  // if a reusable tactic was discovered, describe it concisely
  "context_signals": [string],      // what context clues were relevant to this task
  "confidence": float               // 0.0–1.0: how confident are you in these learnings
}

User: {trace_json}
"""


class LearningExtractor:
    """Extracts structured learnings from agent run traces using an LLM."""
    
    def __init__(self, model: str = "claude-sonnet-4-20250514", use_openai: bool = False):
        """
        Initialize the extractor.
        
        Args:
            model: Model to use for extraction (Claude by default)
            use_openai: If True, use OpenAI API instead of Anthropic
        """
        self.model = model
        self.use_openai = use_openai
        
        # Initialize clients
        if self.use_openai:
            self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            # For Claude, we'll use a simple HTTP call or mock for now
            self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
    
    def extract_from_run(self, run_id: UUID) -> Optional[Learning]:
        """
        Extract learnings from a completed run.
        
        Args:
            run_id: UUID of the run to extract learnings from
            
        Returns:
            Learning object if extraction successful, None otherwise
        """
        with get_session() as session:
            run = session.query(Run).filter(Run.id == run_id).first()
            if not run:
                raise ValueError(f"Run {run_id} not found")
            
            # Build trace JSON for the LLM
            trace_data = {
                "task_description": run.task_description,
                "task_class": run.task_class,
                "outcome": run.outcome,
                "failure_reason": run.failure_reason,
                "tool_calls": run.tool_calls,
                "steps": run.steps,
                "tokens_used": run.tokens_used,
                "latency_ms": run.latency_ms,
            }
            
            return self.extract_from_trace(trace_data, run_id, run.task_class, run.outcome, session)
    
    def extract_from_trace(
        self,
        trace_data: Dict[str, Any],
        run_id: UUID,
        task_class: str,
        outcome: str,
        session=None,
    ) -> Optional[Learning]:
        """
        Extract learnings from trace data.
        
        Args:
            trace_data: Dictionary containing trace information
            run_id: UUID of the originating run
            task_class: Task classification
            outcome: Run outcome
            session: Optional DB session to persist the learning
            
        Returns:
            Learning object if extraction successful, None otherwise
        """
        prompt = EXTRACTION_PROMPT.format(trace_json=json.dumps(trace_data, indent=2))
        
        try:
            # Call LLM for extraction
            if self.use_openai:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are an agent improvement analyst. Output ONLY valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=1000,
                )
                extraction_json = response.choices[0].message.content.strip()
            else:
                # Mock extraction for development without API keys
                extraction_json = self._mock_extraction(trace_data)
            
            # Parse the JSON response
            extraction = json.loads(extraction_json)
            
            # Create Learning object
            learning = Learning(
                run_id=run_id,
                task_class=task_class,
                what_worked=extraction.get("what_worked", []),
                what_failed=extraction.get("what_failed", []),
                root_cause=extraction.get("root_cause"),
                reusable_skill=extraction.get("reusable_skill"),
                context_signals=extraction.get("context_signals", []),
                confidence=float(extraction.get("confidence", 0.5)),
                outcome=outcome,
            )
            
            # Persist to database if session provided
            if session:
                session.add(learning)
            
            return learning
            
        except Exception as e:
            print(f"Error extracting learnings: {e}")
            return None
    
    def _mock_extraction(self, trace_data: Dict[str, Any]) -> str:
        """
        Generate a mock extraction for development/testing.
        In production, this would call the actual LLM API.
        """
        outcome = trace_data.get("outcome", "partial")
        task_class = trace_data.get("task_class", "general")
        
        # Generate realistic mock data based on outcome
        if outcome == "success":
            return json.dumps({
                "what_worked": [
                    "Systematic debugging approach identified the root cause quickly",
                    "Using type hints helped catch errors early"
                ],
                "what_failed": [],
                "root_cause": "Run completed successfully with no major issues",
                "reusable_skill": f"When tackling {task_class} tasks, start by understanding the existing code structure before making changes",
                "context_signals": ["error messages", "type signatures", "test failures"],
                "confidence": 0.85
            })
        elif outcome == "failure":
            failure_reason = trace_data.get("failure_reason", "unknown")
            return json.dumps({
                "what_worked": [
                    "Initial analysis correctly identified the problem area"
                ],
                "what_failed": [
                    f"Agent got stuck in a loop when handling {failure_reason}",
                    "Did not validate assumptions before proceeding"
                ],
                "root_cause": f"The agent failed due to {failure_reason}, indicating a need for better error handling",
                "reusable_skill": f"For {task_class} tasks, always validate tool outputs and set iteration limits",
                "context_signals": ["repeated tool calls", "increasing token count", "no progress in steps"],
                "confidence": 0.75
            })
        else:  # partial
            return json.dumps({
                "what_worked": [
                    "Core functionality was implemented correctly"
                ],
                "what_failed": [
                    "Edge cases were not fully handled",
                    "Some error conditions were missed"
                ],
                "root_cause": "The solution works for happy path but lacks robustness for edge cases",
                "reusable_skill": f"When implementing {task_class} solutions, explicitly consider edge cases and error handling upfront",
                "context_signals": ["missing test coverage", "unhandled exceptions"],
                "confidence": 0.70
            })


def extract_learnings(run_id: UUID) -> Optional[Learning]:
    """Convenience function to extract learnings from a run."""
    extractor = LearningExtractor()
    return extractor.extract_from_run(run_id)
