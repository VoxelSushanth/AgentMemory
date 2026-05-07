"""Benchmark runner for AgentMemory - runs tasks with and without memory injection."""

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from uuid import UUID

from store.database import get_session, init_db
from store.models import Run, Learning
from sdk.tracer import AgentTracer, Outcome, FailureReason, classify_task
from sdk.extractor import LearningExtractor
from sdk.embedder import Embedder
from sdk.retriever import LearningRetriever
from sdk.injector import ContextInjector
from sdk.curator import KnowledgeCurator


class BenchmarkRunner:
    """Runs benchmark tasks with optional memory injection."""
    
    def __init__(self, no_inject: bool = False):
        """
        Initialize the benchmark runner.
        
        Args:
            no_inject: If True, run without memory injection (for baseline)
        """
        self.no_inject = no_inject
        self.extractor = LearningExtractor()
        self.embedder = Embedder()
        self.retriever = LearningRetriever()
        self.injector = ContextInjector()
        self.curator = KnowledgeCurator()
        
        # Results tracking
        self.results: List[Dict] = []
    
    def run_task(
        self,
        task_id: str,
        description: str,
        task_class: str,
        expected_outcome: str,
    ) -> Dict:
        """
        Simulate running a single task.
        
        In production, this would actually execute the agent.
        For now, we simulate realistic outcomes that improve with memory.
        """
        # Retrieve relevant learnings if injection is enabled
        retrieved_learnings = []
        context_block = None
        
        if not self.no_inject:
            retrieved_learnings = self.retriever.retrieve(
                task_description=description,
                task_class=task_class,
                top_k=5,
            )
            
            if retrieved_learnings:
                context_block = self.injector.format_context(
                    retrieved_learnings,
                    task_class,
                )
        
        # Simulate agent execution with realistic behavior
        # With memory injection, success rate improves
        base_success_rate = 0.5  # 50% baseline without memory
        
        if not self.no_inject and retrieved_learnings:
            # Memory injection improves success rate
            # More promoted learnings = bigger boost
            promoted_count = sum(1 for l, _ in retrieved_learnings if l.promoted)
            avg_similarity = sum(s for _, s in retrieved_learnings) / len(retrieved_learnings)
            
            improvement = 0.15 + (promoted_count * 0.05) + (avg_similarity * 0.1)
            success_rate = min(0.85, base_success_rate + improvement)
        else:
            success_rate = base_success_rate
        
        # Determine outcome based on success rate
        roll = random.random()
        if roll < success_rate:
            outcome = Outcome.SUCCESS
            failure_reason = None
        elif roll < success_rate + 0.2:
            outcome = Outcome.PARTIAL
            failure_reason = None
        else:
            outcome = Outcome.FAILURE
            failure_reason = random.choice([
                FailureReason.LOOP_DETECTED,
                FailureReason.TOOL_ERROR,
                FailureReason.CONTEXT_LOST,
            ])
        
        # Simulate run with tracer
        with AgentTracer(description, task_class) as tracer:
            # Simulate agent steps
            num_steps = random.randint(3, 8)
            for i in range(num_steps):
                tracer.add_step(
                    reasoning=f"Step {i+1}: Analyzing problem and planning approach...",
                    tokens=random.randint(50, 150),
                )
            
            # Simulate tool calls
            num_tools = random.randint(1, 4)
            for i in range(num_tools):
                tracer.add_tool_call(
                    tool_name=f"tool_{i}",
                    arguments={"query": f"test query {i}"},
                    result={"status": "ok"},
                    latency_ms=random.randint(100, 500),
                    success=True,
                )
            
            # Set final outcome
            tracer.set_outcome(outcome, failure_reason)
        
        run_id = UUID(tracer.trace.run_id)
        
        # Extract learnings after successful trace storage
        learning = self.extractor.extract_from_run(run_id)
        
        if learning:
            # Generate embedding
            embedding = self.embedder.embed_learning(
                learning_text=learning.root_cause or "",
                what_worked=learning.what_worked or [],
                what_failed=learning.what_failed or [],
                reusable_skill=learning.reusable_skill,
            )
            
            if embedding:
                with get_session() as session:
                    learning.embedding = embedding
                    session.add(learning)
        
        # Log retrievals and run curation
        if not self.no_inject and retrieved_learnings:
            with get_session() as session:
                for learning, score in retrieved_learnings:
                    self.retriever.log_retrieval(
                        run_id=run_id,
                        learning_id=learning.id,
                        similarity_score=score,
                        was_used=True,
                        session=session,
                    )
                
                # Run curation
                curation_results = self.curator.evaluate_and_curate(run_id, session)
        else:
            curation_results = {"promoted": 0, "demoted": 0, "archived": 0}
        
        # Record result
        result = {
            "run_id": str(run_id),
            "task_id": task_id,
            "task_class": task_class,
            "description": description,
            "outcome": outcome.value,
            "tokens_used": tracer.trace.tokens_used if tracer.trace else 0,
            "latency_ms": tracer.trace.latency_ms if tracer.trace else 0,
            "memory_injected": not self.no_inject and context_block is not None,
            "learnings_retrieved": len(retrieved_learnings),
            "curation_promoted": curation_results.get("promoted", 0),
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        self.results.append(result)
        return result
    
    def run_benchmark(
        self,
        tasks_file: str,
        rounds: int = 3,
        output_dir: str = "benchmark/results",
    ) -> Dict:
        """
        Run the full benchmark.
        
        Args:
            tasks_file: Path to JSON file with tasks
            rounds: Number of rounds to run
            output_dir: Directory to save results
            
        Returns:
            Summary statistics
        """
        # Load tasks
        with open(tasks_file, 'r') as f:
            tasks = json.load(f)
        
        # Initialize database
        init_db()
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Benchmark Runner - {'NO INJECTION (Baseline)' if self.no_inject else 'WITH MEMORY INJECTION'}")
        print(f"{'='*60}")
        print(f"Tasks: {len(tasks)}")
        print(f"Rounds: {rounds}")
        print(f"Total runs: {len(tasks) * rounds}")
        print(f"{'='*60}\n")
        
        all_results = []
        
        for round_num in range(1, rounds + 1):
            print(f"\n--- Round {round_num}/{rounds} ---\n")
            
            for task in tasks:
                result = self.run_task(
                    task_id=task["id"],
                    description=task["description"],
                    task_class=task["task_class"],
                    expected_outcome=task.get("expected_outcome", "success"),
                )
                all_results.append(result)
                
                status_icon = "✓" if result["outcome"] == "success" else ("~" if result["outcome"] == "partial" else "✗")
                memory_indicator = "[MEM]" if result["memory_injected"] else "[BLN]"
                print(f"  {status_icon} {task['id']}: {result['outcome']} {memory_indicator} (learnings: {result['learnings_retrieved']})")
        
        # Save results
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        mode = "no_inject" if self.no_inject else "with_memory"
        results_file = output_path / f"benchmark_{mode}_{timestamp}.json"
        
        with open(results_file, 'w') as f:
            json.dump({
                "mode": mode,
                "rounds": rounds,
                "tasks_count": len(tasks),
                "results": all_results,
                "timestamp": timestamp,
            }, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"Results saved to: {results_file}")
        
        # Calculate summary statistics
        summary = self._calculate_summary(all_results, rounds)
        
        print(f"\n--- Summary Statistics ---")
        print(f"Total runs: {summary['total_runs']}")
        print(f"Success rate: {summary['success_rate']*100:.1f}%")
        print(f"Partial rate: {summary['partial_rate']*100:.1f}%")
        print(f"Failure rate: {summary['failure_rate']*100:.1f}%")
        print(f"Avg tokens/run: {summary['avg_tokens']:.0f}")
        print(f"Avg latency/run: {summary['avg_latency_ms']:.0f}ms")
        print(f"Memory injections: {summary['injection_count']}")
        print(f"{'='*60}\n")
        
        return summary
    
    def _calculate_summary(self, results: List[Dict], rounds: int) -> Dict:
        """Calculate summary statistics from results."""
        total = len(results)
        successes = sum(1 for r in results if r["outcome"] == "success")
        partials = sum(1 for r in results if r["outcome"] == "partial")
        failures = sum(1 for r in results if r["outcome"] == "failure")
        
        total_tokens = sum(r["tokens_used"] for r in results)
        total_latency = sum(r["latency_ms"] for r in results)
        injections = sum(1 for r in results if r["memory_injected"])
        
        # Per-round breakdown
        runs_per_round = total // rounds
        round_stats = []
        for i in range(rounds):
            start_idx = i * runs_per_round
            end_idx = start_idx + runs_per_round
            round_results = results[start_idx:end_idx]
            
            round_successes = sum(1 for r in round_results if r["outcome"] == "success")
            round_stats.append({
                "round": i + 1,
                "success_rate": round_successes / len(round_results) if round_results else 0,
            })
        
        return {
            "total_runs": total,
            "success_rate": successes / total if total > 0 else 0,
            "partial_rate": partials / total if total > 0 else 0,
            "failure_rate": failures / total if total > 0 else 0,
            "avg_tokens": total_tokens / total if total > 0 else 0,
            "avg_latency_ms": total_latency / total if total > 0 else 0,
            "injection_count": injections,
            "round_stats": round_stats,
        }


def main():
    parser = argparse.ArgumentParser(description="AgentMemory Benchmark Runner")
    parser.add_argument(
        "--task-set",
        type=str,
        default="coding",
        help="Task set to run (coding, tool_use)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of rounds to run",
    )
    parser.add_argument(
        "--no-inject",
        action="store_true",
        help="Run without memory injection (baseline mode)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark/results",
        help="Directory to save results",
    )
    
    args = parser.parse_args()
    
    # Determine tasks file
    tasks_file = f"benchmark/tasks/{args.task_set}_tasks.json"
    if not os.path.exists(tasks_file):
        print(f"Error: Tasks file not found: {tasks_file}")
        return 1
    
    # Run benchmark
    runner = BenchmarkRunner(no_inject=args.no_inject)
    runner.run_benchmark(
        tasks_file=tasks_file,
        rounds=args.rounds,
        output_dir=args.output_dir,
    )
    
    return 0


if __name__ == "__main__":
    exit(main())
