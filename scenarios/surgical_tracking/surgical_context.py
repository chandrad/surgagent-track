"""
Surgical Context-Aware Evaluation Module (Enhancement 2)

Evaluates tracking predictions considering surgical semantics:
- Phase consistency: Do detections align with surgical workflow?
- Tool-tool interactions: Are instruments working together detected?
- Critical event detection: Bleeding, handoffs, unexpected tools
- Real-time performance tiers

Author: SurgAgent-Track Team
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import json

from surg_track_common import (
    TrackingPrediction,
    FramePrediction,
    SurgicalPhase,
    SurgicalContextScore,
    RealTimePerformance,
    FeedbackHint,
    ReasoningStep,
    ToolSwitch,
    RecoveryEvent,
)


# =============================================================================
# Surgical Phase Tool Constraints
# =============================================================================

# Expected tools per surgical phase (cholecystectomy)
PHASE_TOOL_CONSTRAINTS = {
    "preparation": {
        "expected": ["grasper"],
        "forbidden": ["clipper", "scissors"],
    },
    "calot_triangle_dissection": {
        "expected": ["grasper", "hook", "bipolar"],
        "forbidden": [],
    },
    "clipping_cutting": {
        "expected": ["clipper", "scissors", "grasper"],
        "forbidden": ["hook"],  # Hook shouldn't be active during clipping
    },
    "gallbladder_dissection": {
        "expected": ["grasper", "hook", "bipolar"],
        "forbidden": ["clipper"],
    },
    "gallbladder_packaging": {
        "expected": ["grasper", "specimen_bag"],
        "forbidden": [],
    },
    "cleaning_coagulation": {
        "expected": ["irrigator", "bipolar", "grasper"],
        "forbidden": [],
    },
    "gallbladder_retraction": {
        "expected": ["grasper"],
        "forbidden": [],
    },
}

# Tool pairs that commonly work together
TOOL_INTERACTIONS = [
    ("grasper", "hook"),        # Grasping while dissecting
    ("grasper", "clipper"),     # Holding duct while clipping
    ("grasper", "scissors"),    # Holding while cutting
    ("grasper", "bipolar"),     # Holding while coagulating
    ("irrigator", "grasper"),   # Irrigating while manipulating
]


def evaluate_phase_consistency(
    predictions: List[FramePrediction],
    phases: List[SurgicalPhase],
    ground_truth: List[Dict]
) -> Tuple[float, int]:
    """
    Evaluate if detected tools are consistent with surgical phase.
    
    Returns:
        (consistency_score, violation_count)
    """
    violations = 0
    total_checks = 0
    
    for pred in predictions:
        frame = pred.frame
        
        # Find which phase this frame belongs to
        current_phase = None
        for phase in phases:
            if phase.start_frame <= frame <= phase.end_frame:
                current_phase = phase.phase
                break
        
        if current_phase is None:
            continue
            
        constraints = PHASE_TOOL_CONSTRAINTS.get(current_phase, {})
        forbidden = set(constraints.get("forbidden", []))
        
        # Check for forbidden tools
        for instrument in pred.instruments:
            tool_type = instrument.tool_type.lower()
            total_checks += 1
            
            if tool_type in forbidden:
                violations += 1
    
    if total_checks == 0:
        return 1.0, 0
    
    consistency = 1.0 - (violations / total_checks)
    return max(0.0, consistency), violations


def evaluate_tool_interactions(
    predictions: List[FramePrediction],
    ground_truth: List[Dict]
) -> float:
    """
    Evaluate detection of tool-tool interactions.
    
    Returns interaction detection score (0-1).
    """
    detected_interactions = 0
    gt_interactions = 0
    
    for i, pred in enumerate(predictions):
        if i >= len(ground_truth):
            break
            
        gt_frame = ground_truth[i]
        gt_tools = set()
        pred_tools = set()
        
        # Extract ground truth tools
        if "instruments" in gt_frame:
            for inst in gt_frame["instruments"]:
                tool_type = inst.get("tool_type", "unknown").lower()
                gt_tools.add(tool_type)
        
        # Extract predicted tools
        for inst in pred.instruments:
            pred_tools.add(inst.tool_type.lower())
        
        # Check for known interactions in ground truth
        for tool1, tool2 in TOOL_INTERACTIONS:
            if tool1 in gt_tools and tool2 in gt_tools:
                gt_interactions += 1
                
                # Check if prediction detected both
                if tool1 in pred_tools and tool2 in pred_tools:
                    detected_interactions += 1
    
    if gt_interactions == 0:
        return 1.0  # No interactions to detect
    
    return detected_interactions / gt_interactions


def evaluate_critical_events(
    predictions: List[FramePrediction],
    ground_truth: List[Dict],
    critical_events: Optional[List[Dict]] = None
) -> float:
    """
    Evaluate detection of critical surgical events.
    
    Critical events include:
    - Bleeding: All tools should be tracked
    - Tool handoffs: Track ID should persist
    - Unexpected tool appearance
    
    Returns critical event detection score (0-1).
    """
    if not critical_events:
        # No critical events defined, return base score
        return 0.8
    
    events_detected = 0
    total_events = len(critical_events)
    
    for event in critical_events:
        event_type = event.get("type")
        frame = event.get("frame")
        
        if frame >= len(predictions):
            continue
        
        pred = predictions[frame]
        
        if event_type == "bleeding":
            # During bleeding, all GT tools should be tracked
            gt_tools = event.get("required_tools", [])
            pred_tools = set(inst.tool_type.lower() for inst in pred.instruments)
            
            if all(tool in pred_tools for tool in gt_tools):
                events_detected += 1
                
        elif event_type == "handoff":
            # Track ID should persist across handoff
            expected_track_id = event.get("track_id")
            if any(inst.track_id == expected_track_id for inst in pred.instruments):
                events_detected += 1
                
        elif event_type == "unexpected_tool":
            # Should detect the unexpected tool
            unexpected_tool = event.get("tool_type")
            if any(inst.tool_type.lower() == unexpected_tool for inst in pred.instruments):
                events_detected += 1
    
    if total_events == 0:
        return 1.0
    
    return events_detected / total_events


def evaluate_realtime_performance(
    processing_time_ms: Optional[int],
    num_frames: int
) -> RealTimePerformance:
    """
    Evaluate real-time performance tier.
    
    Tiers:
    - Tier 1: <50ms average (real-time capable)
    - Tier 2: <200ms average (near real-time)
    - Tier 3: <500ms average (offline acceptable)
    """
    if processing_time_ms is None or num_frames == 0:
        # Default to offline tier if no timing info
        return RealTimePerformance(
            tier="tier3_offline",
            avg_latency_ms=500.0,
            max_latency_ms=500.0,
            meets_realtime=False,
            score=0.5
        )
    
    avg_latency = processing_time_ms / num_frames
    
    if avg_latency < 50:
        tier = "tier1_realtime"
        score = 1.0
        meets_realtime = True
    elif avg_latency < 200:
        tier = "tier2_near_realtime"
        score = 0.75
        meets_realtime = False
    else:
        tier = "tier3_offline"
        score = 0.5
        meets_realtime = False
    
    return RealTimePerformance(
        tier=tier,
        avg_latency_ms=avg_latency,
        max_latency_ms=avg_latency * 1.5,  # Estimate
        meets_realtime=meets_realtime,
        score=score
    )


def evaluate_surgical_context(
    predictions: TrackingPrediction,
    ground_truth: List[Dict],
    phases: Optional[List[SurgicalPhase]] = None,
    critical_events: Optional[List[Dict]] = None
) -> Tuple[SurgicalContextScore, RealTimePerformance]:
    """
    Full surgical context evaluation.
    
    Returns:
        (SurgicalContextScore, RealTimePerformance)
    """
    # Default phases if not provided
    if phases is None:
        # Assume single phase for the episode
        phases = [SurgicalPhase(
            phase="gallbladder_dissection",
            start_frame=0,
            end_frame=len(predictions.predictions)
        )]
    
    # Phase consistency
    phase_consistency, violations = evaluate_phase_consistency(
        predictions.predictions, phases, ground_truth
    )
    
    # Tool interactions
    interaction_score = evaluate_tool_interactions(
        predictions.predictions, ground_truth
    )
    
    # Critical events
    critical_score = evaluate_critical_events(
        predictions.predictions, ground_truth, critical_events
    )
    
    # Real-time performance
    realtime_perf = evaluate_realtime_performance(
        predictions.processing_time_ms,
        len(predictions.predictions)
    )
    
    context_score = SurgicalContextScore(
        phase_consistency=phase_consistency,
        tool_interaction_score=interaction_score,
        critical_event_detection=critical_score,
        phase_violations=violations
    )
    
    return context_score, realtime_perf


def generate_surgical_context_hints(
    predictions: TrackingPrediction,
    context_score: SurgicalContextScore,
    phases: Optional[List[SurgicalPhase]] = None
) -> List[FeedbackHint]:
    """
    Generate feedback hints based on surgical context analysis.
    """
    hints = []
    
    # Phase violation hints
    if context_score.phase_violations > 0:
        hints.append(FeedbackHint(
            hint_type="false_positive",
            frames=[],  # Would need to track specific frames
            message=f"Detected {context_score.phase_violations} phase-inconsistent tools",
            suggested_action="Review tool classifications against surgical phase"
        ))
    
    # Low interaction score
    if context_score.tool_interaction_score < 0.7:
        hints.append(FeedbackHint(
            hint_type="missed_detection",
            frames=[],
            message="Missing tool-tool interaction detections",
            suggested_action="Use ByteTrack or DeepSORT for better association"
        ))
    
    # Critical event detection
    if context_score.critical_event_detection < 0.8:
        hints.append(FeedbackHint(
            hint_type="missed_detection",
            frames=[],
            message="Some critical surgical events were not properly tracked",
            suggested_action="Ensure all instruments visible during bleeding events"
        ))
    
    return hints


# =============================================================================
# New Composite Scoring Formula
# =============================================================================

def calculate_composite_score(
    hota: float,
    map_score: float,
    surgical_context: Optional[SurgicalContextScore] = None,
    realtime_perf: Optional[RealTimePerformance] = None,
    reasoning_quality: Optional[float] = None,
    improvement: Optional[float] = None
) -> float:
    """
    Calculate new composite score using enhanced formula.
    
    Formula:
    0.35 × HOTA +
    0.25 × mAP +
    0.15 × Surgical Context Score +
    0.10 × Real-time Performance +
    0.10 × Agent Reasoning Quality +
    0.05 × Improvement After Feedback
    """
    # Core metrics (always available)
    score = 0.35 * hota + 0.25 * map_score
    
    # Surgical context (default to neutral if not available)
    if surgical_context:
        ctx_score = (
            surgical_context.phase_consistency * 0.4 +
            surgical_context.tool_interaction_score * 0.3 +
            surgical_context.critical_event_detection * 0.3
        )
        score += 0.15 * ctx_score
    else:
        score += 0.15 * 0.5  # Neutral default
    
    # Real-time performance
    if realtime_perf:
        score += 0.10 * realtime_perf.score
    else:
        score += 0.10 * 0.5  # Neutral default
    
    # Reasoning quality
    if reasoning_quality is not None:
        score += 0.10 * reasoning_quality
    else:
        score += 0.10 * 0.5  # Neutral default
    
    # Improvement after feedback
    if improvement is not None:
        score += 0.05 * min(improvement, 1.0)  # Cap at 1.0
    else:
        score += 0.05 * 0.0  # No bonus if no refinement
    
    return min(score, 1.0)  # Cap at 1.0


# =============================================================================
# Enhancement 1: Reasoning Quality Evaluation
# =============================================================================

def evaluate_reasoning_quality(predictions: TrackingPrediction) -> float:
    """
    Evaluate the quality of the agent's reasoning trace.
    
    Scoring criteria:
    - Completeness: Did agent log all stages? (0.3)
    - Tool selection reasoning: Are tool choices explained? (0.25)
    - Failure recovery: Did agent handle failures well? (0.25)
    - Quality checkpoints: Did agent monitor its performance? (0.2)
    
    Returns:
        Reasoning quality score (0-1)
    """
    score = 0.0
    
    # 1. Completeness: Check for all expected stages
    expected_stages = {"scene_analysis", "tool_selection", "tracking", "validation"}
    if predictions.reasoning_trace:
        logged_stages = {step.stage for step in predictions.reasoning_trace}
        completeness = len(logged_stages & expected_stages) / len(expected_stages)
        score += 0.30 * completeness
    else:
        score += 0.0  # No reasoning trace at all
    
    # 2. Tool selection reasoning
    if predictions.tool_switches:
        # More tool switches with reasoning = better adaptability
        switches_with_reasons = sum(
            1 for switch in predictions.tool_switches 
            if switch.reasoning and len(switch.reasoning) > 10
        )
        tool_reasoning_score = min(switches_with_reasons / 3.0, 1.0)  # Cap at 3 switches
        score += 0.25 * tool_reasoning_score
    elif predictions.reasoning_trace:
        # Check if tool selection was reasoned in trace
        tool_selections = [
            step for step in predictions.reasoning_trace 
            if step.stage == "tool_selection"
        ]
        if tool_selections:
            score += 0.25 * 0.5  # Partial credit
    
    # 3. Failure recovery
    if predictions.failure_recovery_events:
        successful_recoveries = sum(
            1 for event in predictions.failure_recovery_events 
            if event.success
        )
        total_failures = len(predictions.failure_recovery_events)
        if total_failures > 0:
            recovery_rate = successful_recoveries / total_failures
            score += 0.25 * recovery_rate
        else:
            score += 0.25 * 1.0  # No failures = good
    else:
        # No recovery events logged - give partial credit if no failures detected
        score += 0.25 * 0.5
    
    # 4. Quality checkpoints
    if predictions.quality_checkpoints:
        num_checkpoints = len(predictions.quality_checkpoints)
        # Expect at least 3 checkpoints for a 30-second video
        checkpoint_score = min(num_checkpoints / 3.0, 1.0)
        score += 0.20 * checkpoint_score
    else:
        score += 0.20 * 0.0  # No quality monitoring
    
    # Bonus: Per-frame confidence scores
    if predictions.confidence_scores:
        # Having confidence scores shows careful tracking
        if len(predictions.confidence_scores) > 0:
            score = min(score + 0.05, 1.0)  # Small bonus
    
    return min(score, 1.0)

