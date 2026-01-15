# SurgAgent-Track: Enhanced Evaluation Framework

## Based on Anthropic's Best Practices for Agent Evaluations

*Reference: [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)*

---

## Key Improvements from Anthropic's Article

### 1. Task/Trial Structure

**Before:** Single run per episode  
**After:** Multiple trials per task with statistical aggregation

```python
@dataclass
class EvalTask:
    """A single evaluation task with defined inputs and success criteria."""
    task_id: str
    episode_id: str
    difficulty: str
    description: str
    success_criteria: List[str]
    reference_solution: Optional[Dict]  # Known-working output

@dataclass
class EvalTrial:
    """One attempt at a task."""
    trial_id: str
    task_id: str
    trial_number: int  # 1, 2, 3...
    transcript: List[Dict]  # Full record of agent actions
    outcome: Dict  # Final state (predictions, scores)
    grader_results: Dict[str, float]  # Per-grader scores
```

### 2. Non-Determinism Handling: pass@k and pass^k

**Problem:** Agent outputs vary between runs
**Solution:** Run multiple trials and use appropriate aggregation

```python
def compute_pass_at_k(trial_results: List[bool], k: int) -> float:
    """
    Probability of at least one success in k attempts.
    
    Use when: One correct solution is sufficient
    Example: Finding a tracking strategy that works
    """
    if k > len(trial_results):
        k = len(trial_results)
    
    # Count successful trials
    successes = sum(trial_results[:k])
    return 1.0 if successes >= 1 else 0.0

def compute_pass_to_k(trial_results: List[bool], k: int) -> float:
    """
    Probability that ALL k trials succeed.
    
    Use when: Consistency is essential (clinical applications)
    Example: Reliable instrument counting every time
    
    Formula: (success_rate)^k
    """
    success_rate = sum(trial_results) / len(trial_results)
    return success_rate ** k
```

### 3. Three Types of Graders

| Grader Type | SurgAgent-Track Implementation | Use Case |
|-------------|-------------------------------|----------|
| **Code-based** | IoU matching, HOTA calculation | Deterministic metrics |
| **Model-based** | LLM reasoning quality assessment | Nuanced evaluation |
| **Human** | Expert review sample | Calibration & validation |

```python
@dataclass
class Graders:
    """Combined grading approach following Anthropic best practices."""
    
    # Code-based (deterministic, fast)
    tracking_accuracy: CodeGrader  # HOTA, MOTA, IDF1
    detection_precision: CodeGrader  # mAP
    speed_tier: CodeGrader  # <50ms, <200ms, <500ms
    
    # Model-based (flexible, captures nuance)
    reasoning_quality: LLMGrader  # Evaluate trace completeness
    clinical_plausibility: LLMGrader  # Does prediction make sense?
    
    # Human (gold standard, occasional)
    expert_validation: HumanGrader  # Periodic calibration
```

### 4. Capability vs Regression Evals

**Capability Evals:** What can this agent do? (Low initial pass rate, hill to climb)  
**Regression Evals:** Does it still do what it used to? (Near 100% pass rate)

```python
class EvalSuite:
    """Collection of tasks for specific capability assessment."""
    
    CAPABILITY_SUITE = {
        "smoke_handling": {
            "description": "Can agent track through smoke?",
            "target_pass_rate": 0.60,  # Start low, improve
            "tasks": ["smoke_01", "smoke_02", "smoke_03"]
        },
        "occlusion_recovery": {
            "description": "Can agent recover from track loss?",
            "target_pass_rate": 0.50,
            "tasks": ["occlusion_01", "occlusion_02"]
        },
        "multi_instrument": {
            "description": "Can agent track 4+ instruments?",
            "target_pass_rate": 0.40,
            "tasks": ["multi_01", "multi_02"]
        }
    }
    
    REGRESSION_SUITE = {
        "basic_tracking": {
            "description": "Can agent still track in clear scenes?",
            "target_pass_rate": 0.95,  # Should always pass
            "tasks": ["basic_01", "basic_02", "basic_03"]
        },
        "api_contract": {
            "description": "Does agent return valid predictions?",
            "target_pass_rate": 1.00,
            "tasks": ["format_01", "schema_01"]
        }
    }
```

### 5. Grade Outcomes, Not Paths

**Anthropic insight:** "It's often better to grade what the agent produced, not the path it took."

**Before:**
```python
# Too rigid - checks specific tool sequence
if agent.used_tool("yolo") and agent.used_tool("bytetrack"):
    pass
```

**After:**
```python
# Flexible - checks result quality
if tracking_metrics.hota >= 0.6 and predictions_valid:
    pass  # Don't care HOW agent achieved it
```

### 6. Partial Credit Scoring

**Problem:** Binary pass/fail loses nuance  
**Solution:** Multi-dimensional scoring with partial credit

```python
def compute_partial_credit(trial: EvalTrial) -> float:
    """
    Award partial credit for partially successful attempts.
    
    Example: Agent detects instruments correctly but tracking fails
    should score better than complete failure.
    """
    score = 0.0
    
    # Detection component (can succeed even if tracking fails)
    if trial.outcome["detection_correct"]:
        score += 0.4
    
    # Tracking component
    if trial.outcome["tracking_accurate"]:
        score += 0.3
    
    # Reasoning component (credit for good process even if result wrong)
    if trial.outcome["reasoning_complete"]:
        score += 0.2
    
    # Clinical plausibility (predictions make sense)
    if trial.outcome["clinically_valid"]:
        score += 0.1
    
    return score  # 0.0 to 1.0
```

### 7. Balanced Problem Sets

**Anthropic insight:** "Test both where behavior should occur and shouldn't."

| Test Type | Example | Why Needed |
|-----------|---------|------------|
| **Should Track** | Visible instrument → Expect detection | Avoid false negatives |
| **Should NOT Track** | Shadow/reflection → Expect no detection | Avoid false positives |
| **Should Adapt** | Smoke appears → Expect strategy change | Test adaptation |
| **Should NOT Adapt** | Brief noise → Expect stability | Avoid over-reaction |

```python
BALANCED_EVAL_SET = {
    # Positive cases (should succeed)
    "positive": [
        {"task": "track_visible_grasper", "expected": "track_found"},
        {"task": "track_through_light_smoke", "expected": "track_maintained"},
    ],
    # Negative cases (should correctly reject)
    "negative": [
        {"task": "ignore_shadow", "expected": "no_false_detection"},
        {"task": "ignore_reflection", "expected": "no_false_detection"},
    ],
    # Edge cases
    "edge": [
        {"task": "instrument_at_frame_edge", "expected": "partial_detection_ok"},
        {"task": "very_brief_occlusion", "expected": "track_maintained"},
    ]
}
```

---

## Enhanced Evaluation Implementation

### New Evaluation Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                   ENHANCED EVALUATION FLOW                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   Task Selection                                                    │
│   ├── Capability Suite (challenging tasks)                          │
│   └── Regression Suite (must-pass tasks)                            │
│                          ↓                                          │
│   Multi-Trial Execution                                             │
│   ├── Trial 1 → Transcript + Outcome                                │
│   ├── Trial 2 → Transcript + Outcome                                │
│   └── Trial 3 → Transcript + Outcome                                │
│                          ↓                                          │
│   Multi-Grader Scoring                                              │
│   ├── Code Graders (HOTA, mAP, speed)                              │
│   ├── Model Graders (reasoning, clinical sense)                     │
│   └── Partial Credit Aggregation                                    │
│                          ↓                                          │
│   Statistical Aggregation                                           │
│   ├── pass@k: At least 1 success in k trials                       │
│   ├── pass^k: All k trials succeed (consistency)                   │
│   └── Mean + Variance across trials                                 │
│                          ↓                                          │
│   Final Report                                                      │
│   ├── Per-task breakdown                                            │
│   ├── Suite-level summaries                                         │
│   └── Confidence intervals                                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Integration with SurgAgent-Track

```python
# Enhanced judge with Anthropic best practices
class EnhancedSurgTrackJudge(GreenAgent):
    
    def __init__(self):
        self.capability_suite = self._load_capability_tasks()
        self.regression_suite = self._load_regression_tasks()
        self.graders = self._init_graders()
    
    async def run_eval(self, req: EvalRequest, updater: TaskUpdater):
        task = self._get_task(req.config["task_id"])
        
        # Run multiple trials for statistical significance
        trials = []
        for trial_num in range(req.config.get("num_trials", 3)):
            trial = await self._run_single_trial(task, trial_num)
            trials.append(trial)
        
        # Grade with all grader types
        for trial in trials:
            trial.grader_results = {
                "tracking": self.graders.tracking_accuracy(trial),
                "detection": self.graders.detection_precision(trial),
                "speed": self.graders.speed_tier(trial),
                "reasoning": await self.graders.reasoning_quality(trial),
                "clinical": await self.graders.clinical_plausibility(trial),
            }
            trial.partial_credit = compute_partial_credit(trial)
        
        # Compute pass@k and pass^k
        successes = [t.passed for t in trials]
        results = {
            "pass_at_1": compute_pass_at_k(successes, 1),
            "pass_at_3": compute_pass_at_k(successes, 3),
            "pass_to_3": compute_pass_to_k(successes, 3),  # Consistency
            "mean_score": np.mean([t.partial_credit for t in trials]),
            "std_score": np.std([t.partial_credit for t in trials]),
        }
        
        return EvalResult(task_id=task.task_id, trials=trials, **results)
```

---

## Summary: What Changed

| Aspect | Before | After (Anthropic Best Practices) |
|--------|--------|----------------------------------|
| **Trials** | Single run | Multiple trials (default: 3) |
| **Metrics** | pass/fail | pass@k, pass^k, partial credit |
| **Graders** | Code only | Code + Model + Human calibration |
| **Task Types** | All same | Capability vs Regression suites |
| **Evaluation** | Path-checking | Outcome-focused |
| **Coverage** | Positive only | Balanced positive/negative |
| **Aggregation** | Mean score | Statistical with confidence |

---

## References

1. Anthropic. "Demystifying evals for AI agents." https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents
2. Luiten et al. "HOTA: Higher Order Tracking Accuracy" IJCV 2021
3. Chen et al. "Evaluating Large Language Models Trained on Code" (pass@k) NeurIPS 2019
4. AgentBench: "Evaluating LLMs as Agents" arXiv 2024
