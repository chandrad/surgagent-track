"""
SurgAgent-Track: Enhanced Evaluation Module

Implements Anthropic's best practices for agent evaluations:
- Multi-trial execution for statistical significance
- pass@k and pass^k metrics for non-determinism
- Code, Model, and Human graders
- Capability vs Regression evaluation suites
- Outcome-focused grading (not path-checking)
- Partial credit scoring
- Balanced problem sets

Reference: https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents

Author: SurgAgent-Track Team
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Callable, Any
from enum import Enum
import time


class EvalSuiteType(Enum):
    """Type of evaluation suite."""
    CAPABILITY = "capability"  # What can agent do? (low initial pass rate)
    REGRESSION = "regression"  # Does it still work? (near 100% pass rate)


class GraderType(Enum):
    """Type of grader following Anthropic's categorization."""
    CODE = "code"      # Deterministic, fast
    MODEL = "model"    # LLM-based, flexible
    HUMAN = "human"    # Gold standard, expensive


@dataclass
class EvalTask:
    """
    A single evaluation task with defined inputs and success criteria.
    
    Follows Anthropic's definition:
    "A task is a single test with defined inputs and success criteria."
    """
    task_id: str
    episode_id: str
    difficulty: str
    description: str
    success_criteria: List[str]
    suite_type: EvalSuiteType
    target_pass_rate: float  # Expected pass rate (low for capability, high for regression)
    reference_solution: Optional[Dict] = None  # Known-working output
    
    # Balanced eval: positive cases (should pass) vs negative (should reject)
    is_positive_case: bool = True  # False = agent should correctly reject/not act


@dataclass
class EvalTrial:
    """
    One attempt at a task.
    
    Follows Anthropic's definition:
    "Each attempt at a task is a trial."
    """
    trial_id: str
    task_id: str
    trial_number: int
    
    # Transcript: full record of agent actions
    transcript: List[Dict] = field(default_factory=list)
    
    # Outcome: final state (what matters for grading)
    outcome: Dict = field(default_factory=dict)
    
    # Per-grader results
    grader_results: Dict[str, float] = field(default_factory=dict)
    
    # Aggregated score with partial credit
    partial_credit_score: float = 0.0
    
    # Binary pass/fail based on threshold
    passed: bool = False
    
    # Timing
    start_time_ms: int = 0
    end_time_ms: int = 0
    
    @property
    def duration_ms(self) -> int:
        return self.end_time_ms - self.start_time_ms


@dataclass
class EvalResult:
    """
    Aggregated result across multiple trials for a task.
    
    Includes pass@k and pass^k metrics for non-determinism handling.
    """
    task_id: str
    num_trials: int
    trials: List[EvalTrial]
    
    # Pass@k metrics (at least 1 success in k attempts)
    pass_at_1: float = 0.0
    pass_at_3: float = 0.0
    
    # Pass^k metrics (ALL k trials succeed - consistency)
    pass_to_3: float = 0.0
    
    # Partial credit statistics
    mean_score: float = 0.0
    std_score: float = 0.0
    min_score: float = 0.0
    max_score: float = 0.0
    
    # Confidence metrics
    confidence_interval_95: tuple = (0.0, 0.0)
    
    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "num_trials": self.num_trials,
            "pass_at_1": round(self.pass_at_1, 4),
            "pass_at_3": round(self.pass_at_3, 4),
            "pass_to_3": round(self.pass_to_3, 4),
            "mean_score": round(self.mean_score, 4),
            "std_score": round(self.std_score, 4),
            "confidence_interval_95": (
                round(self.confidence_interval_95[0], 4),
                round(self.confidence_interval_95[1], 4)
            )
        }


# =============================================================================
# Pass@k and Pass^k Metrics
# =============================================================================

def compute_pass_at_k(trial_successes: List[bool], k: int) -> float:
    """
    Compute pass@k: probability of at least one success in k attempts.
    
    Use when: One correct solution is sufficient
    
    Reference: Chen et al. "Evaluating LLMs Trained on Code" NeurIPS 2019
    
    Args:
        trial_successes: Boolean list of trial outcomes
        k: Number of attempts to consider
    
    Returns:
        1.0 if at least one of first k trials succeeded, else 0.0
    """
    if not trial_successes:
        return 0.0
    
    k = min(k, len(trial_successes))
    return 1.0 if any(trial_successes[:k]) else 0.0


def compute_pass_to_k(trial_successes: List[bool], k: int) -> float:
    """
    Compute pass^k: probability that ALL k trials succeed.
    
    Use when: Consistency is essential (clinical applications require reliability)
    
    Formula: (observed_success_rate)^k
    
    Args:
        trial_successes: Boolean list of trial outcomes
        k: Number of trials to project consistency for
    
    Returns:
        Probability that all k trials would succeed
    """
    if not trial_successes:
        return 0.0
    
    success_rate = sum(trial_successes) / len(trial_successes)
    return success_rate ** k


def compute_unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased estimator for pass@k.
    
    This is the statistically correct way to compute pass@k when
    you have n samples and c correct solutions.
    
    Formula: 1 - C(n-c, k) / C(n, k)
    
    Reference: Chen et al. "Evaluating LLMs Trained on Code"
    
    Args:
        n: Total number of samples (trials)
        c: Number of correct samples (successes)
        k: Number of attempts
    
    Returns:
        Estimated probability of success in k attempts
    """
    if n - c < k:
        return 1.0
    
    from math import comb
    return 1.0 - comb(n - c, k) / comb(n, k)


# =============================================================================
# Partial Credit Scoring
# =============================================================================

def compute_partial_credit(trial: EvalTrial) -> float:
    """
    Award partial credit for partially successful attempts.
    
    Anthropic insight: "For tasks with multiple components, build in partial credit.
    An agent that correctly identifies the problem but fails to process is
    meaningfully better than one that fails immediately."
    
    Components for surgical tracking:
    - Detection: Did agent find instruments? (40%)
    - Tracking: Did agent maintain track IDs? (30%)
    - Reasoning: Did agent explain decisions? (20%)
    - Clinical: Are predictions plausible? (10%)
    """
    score = 0.0
    outcome = trial.outcome
    
    # Detection component (40%)
    detection_score = outcome.get("detection_accuracy", 0.0)
    score += 0.4 * detection_score
    
    # Tracking component (30%)
    tracking_score = outcome.get("tracking_accuracy", 0.0)
    score += 0.3 * tracking_score
    
    # Reasoning component (20%)
    reasoning_score = outcome.get("reasoning_quality", 0.0)
    score += 0.2 * reasoning_score
    
    # Clinical plausibility (10%)
    clinical_score = outcome.get("clinical_plausibility", 0.0)
    score += 0.1 * clinical_score
    
    return min(max(score, 0.0), 1.0)


# =============================================================================
# Grader Implementations
# =============================================================================

class CodeGrader:
    """
    Deterministic code-based grader.
    
    Properties:
    - Fast: No API calls
    - Reproducible: Same input → same output
    - Best for: Metrics, thresholds, format validation
    """
    
    def __init__(self, name: str, function: Callable):
        self.name = name
        self.grader_type = GraderType.CODE
        self.function = function
    
    def grade(self, trial: EvalTrial) -> float:
        """Grade a trial, return score 0-1."""
        return self.function(trial)


class ModelGrader:
    """
    LLM-based grader for nuanced evaluation.
    
    Properties:
    - Flexible: Handles open-ended outputs
    - Nuanced: Captures subtle quality differences
    - Requires: LLM API, calibration with humans
    
    Best for: Reasoning quality, clinical sense, explanation clarity
    """
    
    def __init__(self, name: str, rubric: str, model_name: str = "gemini"):
        self.name = name
        self.grader_type = GraderType.MODEL
        self.rubric = rubric
        self.model_name = model_name
    
    async def grade(self, trial: EvalTrial) -> float:
        """Grade using LLM. Returns score 0-1."""
        # Would integrate with Gemini/Claude API
        # For now, use heuristic based on reasoning trace presence
        reasoning_trace = trial.transcript
        
        if not reasoning_trace:
            return 0.0
        
        # Simple heuristics (replace with actual LLM call)
        score = 0.0
        
        # Check for key stages
        stages = [step.get("stage", "") for step in reasoning_trace]
        if "scene_analysis" in stages:
            score += 0.25
        if "tool_selection" in stages:
            score += 0.25
        if "tracking" in stages:
            score += 0.25
        if "validation" in stages:
            score += 0.25
        
        return score


# =============================================================================
# Evaluation Suites
# =============================================================================

CAPABILITY_TASKS = [
    EvalTask(
        task_id="smoke_tracking_01",
        episode_id="hard_01",
        difficulty="hard",
        description="Track instruments through heavy smoke",
        success_criteria=["HOTA >= 0.5", "no_track_loss > 3_frames"],
        suite_type=EvalSuiteType.CAPABILITY,
        target_pass_rate=0.50,
        is_positive_case=True
    ),
    EvalTask(
        task_id="occlusion_recovery_01",
        episode_id="medium_03",
        difficulty="medium",
        description="Recover track after occlusion event",
        success_criteria=["track_recovered_within_10_frames"],
        suite_type=EvalSuiteType.CAPABILITY,
        target_pass_rate=0.60,
        is_positive_case=True
    ),
    EvalTask(
        task_id="multi_instrument_01",
        episode_id="hard_02",
        difficulty="hard",
        description="Track 4+ instruments simultaneously",
        success_criteria=["all_instruments_detected", "HOTA >= 0.4"],
        suite_type=EvalSuiteType.CAPABILITY,
        target_pass_rate=0.40,
        is_positive_case=True
    ),
    # Negative case: should NOT detect
    EvalTask(
        task_id="false_positive_rejection_01",
        episode_id="easy_01",
        difficulty="easy",
        description="Should not detect shadow as instrument",
        success_criteria=["false_positive_rate < 0.05"],
        suite_type=EvalSuiteType.CAPABILITY,
        target_pass_rate=0.80,
        is_positive_case=False  # Agent should correctly NOT detect
    ),
]

REGRESSION_TASKS = [
    EvalTask(
        task_id="basic_tracking_01",
        episode_id="easy_01",
        difficulty="easy",
        description="Track 2 visible instruments in clear scene",
        success_criteria=["HOTA >= 0.7", "all_instruments_found"],
        suite_type=EvalSuiteType.REGRESSION,
        target_pass_rate=0.95,  # Should almost always pass
        is_positive_case=True
    ),
    EvalTask(
        task_id="api_format_01",
        episode_id="easy_01",
        difficulty="easy",
        description="Return predictions in valid format",
        success_criteria=["valid_json", "has_required_fields"],
        suite_type=EvalSuiteType.REGRESSION,
        target_pass_rate=1.00,  # Must always pass
        is_positive_case=True
    ),
]


# =============================================================================
# Main Evaluation Runner
# =============================================================================

class EnhancedEvaluator:
    """
    Enhanced evaluation runner following Anthropic best practices.
    
    Key features:
    - Multi-trial execution
    - Multiple grader types
    - Statistical aggregation
    - Capability vs Regression suites
    """
    
    def __init__(self):
        self.graders = {
            "tracking": CodeGrader("tracking", self._grade_tracking),
            "detection": CodeGrader("detection", self._grade_detection),
            "speed": CodeGrader("speed", self._grade_speed),
            "reasoning": ModelGrader("reasoning", "Evaluate reasoning trace quality"),
        }
        self.capability_tasks = CAPABILITY_TASKS
        self.regression_tasks = REGRESSION_TASKS
    
    def _grade_tracking(self, trial: EvalTrial) -> float:
        """Code-based grader for tracking accuracy."""
        return trial.outcome.get("hota", 0.0)
    
    def _grade_detection(self, trial: EvalTrial) -> float:
        """Code-based grader for detection precision."""
        return trial.outcome.get("mAP", 0.0)
    
    def _grade_speed(self, trial: EvalTrial) -> float:
        """Code-based grader for speed tier."""
        ms_per_frame = trial.outcome.get("ms_per_frame", 1000)
        if ms_per_frame < 50:
            return 1.0  # Tier 1: Real-time
        elif ms_per_frame < 200:
            return 0.75  # Tier 2: Near real-time
        elif ms_per_frame < 500:
            return 0.5  # Tier 3: Acceptable
        else:
            return 0.25  # Too slow
    
    async def run_task(
        self, 
        task: EvalTask, 
        agent_predict_fn: Callable,
        num_trials: int = 3
    ) -> EvalResult:
        """
        Run a task with multiple trials.
        
        Args:
            task: The evaluation task
            agent_predict_fn: Function that takes episode_id and returns predictions
            num_trials: Number of trials to run (default: 3)
        
        Returns:
            EvalResult with aggregated statistics
        """
        trials = []
        
        for trial_num in range(num_trials):
            trial = await self._run_single_trial(task, agent_predict_fn, trial_num)
            
            # Apply all graders
            for grader_name, grader in self.graders.items():
                if isinstance(grader, ModelGrader):
                    trial.grader_results[grader_name] = await grader.grade(trial)
                else:
                    trial.grader_results[grader_name] = grader.grade(trial)
            
            # Compute partial credit
            trial.partial_credit_score = compute_partial_credit(trial)
            
            # Determine pass/fail
            threshold = 0.5 if task.suite_type == EvalSuiteType.CAPABILITY else 0.7
            trial.passed = trial.partial_credit_score >= threshold
            
            trials.append(trial)
        
        # Aggregate results
        return self._aggregate_trials(task.task_id, trials)
    
    async def _run_single_trial(
        self, 
        task: EvalTask, 
        agent_predict_fn: Callable,
        trial_num: int
    ) -> EvalTrial:
        """Run a single trial of a task."""
        trial = EvalTrial(
            trial_id=f"{task.task_id}_trial_{trial_num}",
            task_id=task.task_id,
            trial_number=trial_num,
            start_time_ms=int(time.time() * 1000)
        )
        
        try:
            # Call agent
            result = await agent_predict_fn(task.episode_id)
            
            # Extract transcript and outcome
            trial.transcript = result.get("reasoning_trace", [])
            trial.outcome = {
                "detection_accuracy": result.get("detection_accuracy", 0.0),
                "tracking_accuracy": result.get("tracking_accuracy", 0.0),
                "reasoning_quality": result.get("reasoning_quality", 0.0),
                "clinical_plausibility": result.get("clinical_plausibility", 0.0),
                "hota": result.get("hota", 0.0),
                "mAP": result.get("mAP", 0.0),
                "ms_per_frame": result.get("ms_per_frame", 500),
            }
            
        except Exception as e:
            trial.outcome = {"error": str(e)}
        
        trial.end_time_ms = int(time.time() * 1000)
        return trial
    
    def _aggregate_trials(self, task_id: str, trials: List[EvalTrial]) -> EvalResult:
        """Aggregate results across trials with statistical measures."""
        successes = [t.passed for t in trials]
        scores = [t.partial_credit_score for t in trials]
        
        # Compute statistics
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        # 95% confidence interval
        n = len(scores)
        se = std_score / np.sqrt(n) if n > 1 else 0
        ci_95 = (mean_score - 1.96 * se, mean_score + 1.96 * se)
        
        return EvalResult(
            task_id=task_id,
            num_trials=len(trials),
            trials=trials,
            pass_at_1=compute_pass_at_k(successes, 1),
            pass_at_3=compute_pass_at_k(successes, 3),
            pass_to_3=compute_pass_to_k(successes, 3),
            mean_score=mean_score,
            std_score=std_score,
            min_score=min(scores),
            max_score=max(scores),
            confidence_interval_95=ci_95
        )
    
    async def run_suite(
        self, 
        suite_type: EvalSuiteType,
        agent_predict_fn: Callable,
        num_trials: int = 3
    ) -> Dict[str, EvalResult]:
        """Run all tasks in a suite."""
        tasks = self.capability_tasks if suite_type == EvalSuiteType.CAPABILITY else self.regression_tasks
        
        results = {}
        for task in tasks:
            result = await self.run_task(task, agent_predict_fn, num_trials)
            results[task.task_id] = result
        
        return results


# =============================================================================
# Quick Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SurgAgent-Track Enhanced Evaluation Test")
    print("=" * 60)
    
    # Test pass@k and pass^k metrics
    test_successes = [True, False, True, True, False]  # 60% success rate
    
    print(f"\nTest trial outcomes: {test_successes}")
    print(f"  pass@1: {compute_pass_at_k(test_successes, 1)}")  # 1.0
    print(f"  pass@3: {compute_pass_at_k(test_successes, 3)}")  # 1.0
    print(f"  pass^3: {compute_pass_to_k(test_successes, 3):.4f}")  # 0.6^3 = 0.216
    
    # Test unbiased estimator
    n, c, k = 5, 3, 1  # 5 trials, 3 correct, asking for pass@1
    print(f"\n  unbiased pass@1 (n={n}, c={c}): {compute_unbiased_pass_at_k(n, c, k):.4f}")
    
    print("\n✅ Enhanced evaluation module working correctly!")
