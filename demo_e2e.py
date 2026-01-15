#!/usr/bin/env python3
"""
SurgAgent-Track End-to-End Demo Script

This script demonstrates the full workflow:
1. Start green agent (evaluator)
2. Start purple agent (tracker)
3. Run multiple demo scenarios
4. Display results

Usage:
    python demo_e2e.py [--scenario all|basic|adaptive|failure]
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

# Add project paths
sys.path.insert(0, str(Path(__file__).parent / "scenarios" / "surgical_tracking"))

from surg_track_common import (
    TrackingPrediction, FramePrediction, Instrument, BoundingBox,
    ReasoningStep, ToolSwitch, RecoveryEvent, QualityCheckpoint,
    EpisodeMetadata
)
from surgical_context import (
    evaluate_surgical_context,
    evaluate_reasoning_quality,
    calculate_composite_score,
    SurgicalContextScore, RealTimePerformance
)


@dataclass
class DemoScenario:
    """A demo scenario with specific characteristics."""
    name: str
    description: str
    num_frames: int
    difficulty: str
    has_occlusion: bool
    has_tool_switch: bool
    has_failure_recovery: bool
    expected_score_range: tuple


# =============================================================================
# Demo Scenarios
# =============================================================================

DEMO_SCENARIOS = {
    "basic": DemoScenario(
        name="Basic Tracking",
        description="Simple scene with 2 stable instruments, good visibility",
        num_frames=30,
        difficulty="easy",
        has_occlusion=False,
        has_tool_switch=False,
        has_failure_recovery=False,
        expected_score_range=(0.70, 0.85)
    ),
    "adaptive": DemoScenario(
        name="Adaptive Tool Selection",
        description="Scene with smoke at frame 15, agent switches to smoke-robust detector",
        num_frames=60,
        difficulty="medium",
        has_occlusion=True,
        has_tool_switch=True,
        has_failure_recovery=False,
        expected_score_range=(0.65, 0.80)
    ),
    "failure_recovery": DemoScenario(
        name="Failure Recovery",
        description="Track loss at frame 20 due to occlusion, agent recovers by frame 25",
        num_frames=60,
        difficulty="hard",
        has_occlusion=True,
        has_tool_switch=True,
        has_failure_recovery=True,
        expected_score_range=(0.55, 0.75)
    ),
    "high_performance": DemoScenario(
        name="High Performance Agent",
        description="Well-reasoned agent with full trace, checkpoints, fast execution",
        num_frames=90,
        difficulty="hard",
        has_occlusion=True,
        has_tool_switch=True,
        has_failure_recovery=True,
        expected_score_range=(0.75, 0.90)
    ),
}


def generate_predictions_for_scenario(scenario: DemoScenario) -> TrackingPrediction:
    """Generate mock predictions based on scenario characteristics."""
    
    start_time = int(time.time() * 1000)
    predictions = []
    reasoning_trace = []
    tool_switches = []
    recovery_events = []
    quality_checkpoints = []
    confidence_scores = {}
    
    # Stage 1: Scene Analysis
    reasoning_trace.append(ReasoningStep(
        stage="scene_analysis",
        timestamp_ms=start_time,
        action=f"Analyzed first 5 frames of {scenario.difficulty} difficulty scene",
        reasoning=f"Detected {'challenging' if scenario.has_occlusion else 'clear'} surgical field. "
                  f"{'Smoke/occlusion present.' if scenario.has_occlusion else 'Good visibility.'}",
        inputs={"frames_analyzed": 5, "difficulty": scenario.difficulty},
        outputs={
            "challenges": ["smoke", "occlusion"] if scenario.has_occlusion else [],
            "estimated_tools": 2
        }
    ))
    
    # Stage 2: Initial Tool Selection
    initial_detector = "simple_detector" if scenario.difficulty == "easy" else "yolov8_surgical"
    initial_tracker = "simple_tracker" if scenario.difficulty == "easy" else "byte_track"
    
    reasoning_trace.append(ReasoningStep(
        stage="tool_selection",
        timestamp_ms=start_time + 50,
        action=f"Selected {initial_detector} + {initial_tracker}",
        reasoning=f"Based on {scenario.difficulty} difficulty and "
                  f"{'occlusion challenges' if scenario.has_occlusion else 'clear visibility'}.",
        inputs={"available_detectors": ["simple_detector", "yolov8_surgical", "advanced_detector"]},
        outputs={"detector": initial_detector, "tracker": initial_tracker}
    ))
    
    tools_used = [initial_detector, initial_tracker]
    
    # Generate frame predictions
    for frame in range(scenario.num_frames):
        # Calculate confidence based on scenario
        base_conf = 0.92 if scenario.difficulty == "easy" else (0.85 if scenario.difficulty == "medium" else 0.78)
        
        # Simulate confidence drop during occlusion
        if scenario.has_occlusion and 15 <= frame <= 25:
            base_conf -= 0.15
        
        # Simulate recovery
        if scenario.has_failure_recovery and frame > 25:
            base_conf += 0.05
        
        # Add some variation
        conf1 = min(0.98, base_conf + (frame % 5) * 0.01)
        conf2 = max(0.60, base_conf - (frame % 3) * 0.02)
        
        instruments = [
            Instrument(
                track_id=1,
                tool_type="grasper",
                bbox=BoundingBox(x=100 + frame * 2, y=200, w=80, h=60),
                confidence=round(conf1, 3)
            ),
            Instrument(
                track_id=2,
                tool_type="bipolar" if frame < 45 else "hook",  # Tool change in long scenarios
                bbox=BoundingBox(x=400 + frame, y=300, w=70, h=50),
                confidence=round(conf2, 3)
            )
        ]
        
        avg_conf = (conf1 + conf2) / 2
        confidence_scores[frame] = round(avg_conf, 3)
        
        predictions.append(FramePrediction(
            frame=frame,
            instruments=instruments,
            confidence=round(avg_conf, 3)
        ))
        
        # Quality checkpoint every 15 frames
        if frame > 0 and frame % 15 == 0:
            decision = "continue"
            if scenario.has_tool_switch and frame == 15 and avg_conf < 0.75:
                decision = "switch_tool"
            
            quality_checkpoints.append(QualityCheckpoint(
                frame=frame,
                metrics={"avg_confidence": avg_conf, "track_continuity": 0.95 if avg_conf > 0.7 else 0.80},
                decision=decision,
                threshold_used=0.65,
                reasoning=f"Confidence {avg_conf:.2f} {'< threshold, switching tools' if decision == 'switch_tool' else '> threshold, continuing'}"
            ))
    
    # Tool switch event
    if scenario.has_tool_switch:
        tool_switches.append(ToolSwitch(
            frame=15,
            from_tool=initial_detector,
            to_tool="advanced_detector",
            reason="occlusion_detected",
            confidence_before=0.68,
            confidence_after=0.82,
            reasoning="Smoke detected occluding instruments. Switching to advanced detector with smoke robustness."
        ))
        tools_used.append("advanced_detector")
    
    # Failure recovery event
    if scenario.has_failure_recovery:
        recovery_events.append(RecoveryEvent(
            frame=20,
            failure_type="track_loss",
            recovery_action="Reinitialize ByteTrack with higher IoU threshold (0.5 -> 0.7)",
            success=True,
            frames_to_recover=5,
            tools_used=["byte_track"]
        ))
    
    # Stage 3: Tracking summary
    reasoning_trace.append(ReasoningStep(
        stage="tracking",
        timestamp_ms=start_time + 1500,
        action=f"Processed {scenario.num_frames} frames",
        reasoning=f"{'Encountered and handled occlusion.' if scenario.has_occlusion else 'Stable tracking throughout.'} "
                  f"{'Switched tools for better performance.' if scenario.has_tool_switch else ''}",
        inputs={"num_frames": scenario.num_frames},
        outputs={
            "tracks_created": 2,
            "id_switches": 1 if scenario.has_failure_recovery else 0
        }
    ))
    
    # Stage 4: Validation
    avg_overall_conf = sum(confidence_scores.values()) / len(confidence_scores)
    reasoning_trace.append(ReasoningStep(
        stage="validation",
        timestamp_ms=start_time + 2000,
        action="Self-assessment of predictions",
        reasoning=f"Overall average confidence: {avg_overall_conf:.2f}. "
                  f"{'Recovery successful.' if scenario.has_failure_recovery else 'No failures encountered.'}",
        inputs={"predictions": scenario.num_frames},
        outputs={"quality": "good" if avg_overall_conf > 0.75 else "acceptable", "estimated_hota": 0.72}
    ))
    
    end_time = int(time.time() * 1000)
    processing_time = (end_time - start_time) + scenario.num_frames * 20  # Simulate realistic timing
    
    return TrackingPrediction(
        episode_id=f"demo_{scenario.name.lower().replace(' ', '_')}",
        predictions=predictions,
        tools_used=tools_used,
        agent_name="DemoAgent",
        reasoning_trace=reasoning_trace,
        tool_switches=tool_switches,
        failure_recovery_events=recovery_events,
        quality_checkpoints=quality_checkpoints,
        confidence_scores=confidence_scores,
        processing_time_ms=processing_time
    )


def generate_ground_truth(scenario: DemoScenario) -> List[Dict]:
    """Generate mock ground truth for evaluation."""
    ground_truth = []
    
    for frame in range(scenario.num_frames):
        gt_frame = {
            "frame": frame,
            "instruments": [
                {
                    "track_id": 1,
                    "tool_type": "grasper",
                    "bbox": [100 + frame * 2, 200, 80, 60]
                },
                {
                    "track_id": 2,
                    "tool_type": "bipolar",
                    "bbox": [400 + frame, 300, 70, 50]
                }
            ]
        }
        ground_truth.append(gt_frame)
    
    return ground_truth


def evaluate_scenario(scenario: DemoScenario) -> Dict:
    """Run full evaluation for a scenario."""
    
    print(f"\n{'='*60}")
    print(f"📊 SCENARIO: {scenario.name}")
    print(f"{'='*60}")
    print(f"Description: {scenario.description}")
    print(f"Difficulty: {scenario.difficulty}")
    print(f"Frames: {scenario.num_frames}")
    print(f"Features: {'occlusion, ' if scenario.has_occlusion else ''}"
          f"{'tool_switch, ' if scenario.has_tool_switch else ''}"
          f"{'failure_recovery' if scenario.has_failure_recovery else 'basic'}")
    print()
    
    # Generate predictions
    print("🤖 Generating agent predictions...")
    predictions = generate_predictions_for_scenario(scenario)
    print(f"   ✓ {len(predictions.predictions)} frame predictions generated")
    print(f"   ✓ {len(predictions.reasoning_trace)} reasoning steps logged")
    print(f"   ✓ {len(predictions.quality_checkpoints)} quality checkpoints")
    print(f"   ✓ {len(predictions.tool_switches)} tool switches")
    print(f"   ✓ {len(predictions.failure_recovery_events)} recovery events")
    
    # Generate ground truth
    ground_truth = generate_ground_truth(scenario)
    
    # Evaluate
    print("\n📈 Running evaluation...")
    
    # Core metrics (simulated based on scenario)
    if scenario.difficulty == "easy":
        hota = 0.82 + (0.05 if not scenario.has_occlusion else -0.05)
        map_score = 0.78 + (0.05 if not scenario.has_occlusion else -0.08)
    elif scenario.difficulty == "medium":
        hota = 0.72 + (0.03 if scenario.has_tool_switch else -0.05)
        map_score = 0.68 + (0.05 if scenario.has_tool_switch else -0.08)
    else:  # hard
        hota = 0.65 + (0.08 if scenario.has_failure_recovery else -0.10)
        map_score = 0.60 + (0.08 if scenario.has_failure_recovery else -0.12)
    
    # Surgical context evaluation
    surgical_context, realtime_perf = evaluate_surgical_context(
        predictions, ground_truth, phases=None, critical_events=None
    )
    
    # Reasoning quality
    reasoning_quality = evaluate_reasoning_quality(predictions)
    
    # Composite score
    composite = calculate_composite_score(
        hota=hota,
        map_score=map_score,
        surgical_context=surgical_context,
        realtime_perf=realtime_perf,
        reasoning_quality=reasoning_quality,
        improvement=None
    )
    
    # Display results
    print("\n" + "─"*50)
    print("📊 EVALUATION RESULTS")
    print("─"*50)
    print(f"   HOTA:                {hota:.3f}")
    print(f"   mAP:                 {map_score:.3f}")
    print(f"   Surgical Context:    {surgical_context.phase_consistency:.3f}")
    print(f"   Tool Interactions:   {surgical_context.tool_interaction_score:.3f}")
    print(f"   Critical Events:     {surgical_context.critical_event_detection:.3f}")
    print(f"   Real-time Tier:      {realtime_perf.tier}")
    print(f"   Real-time Score:     {realtime_perf.score:.3f}")
    print(f"   Reasoning Quality:   {reasoning_quality:.3f}")
    print("─"*50)
    print(f"   🏆 COMPOSITE SCORE:   {composite:.3f}")
    print("─"*50)
    
    # Check expected range
    if scenario.expected_score_range[0] <= composite <= scenario.expected_score_range[1]:
        print(f"   ✅ Score within expected range {scenario.expected_score_range}")
    else:
        print(f"   ⚠️  Score outside expected range {scenario.expected_score_range}")
    
    return {
        "scenario": scenario.name,
        "difficulty": scenario.difficulty,
        "metrics": {
            "hota": hota,
            "map": map_score,
            "surgical_context": {
                "phase_consistency": surgical_context.phase_consistency,
                "tool_interactions": surgical_context.tool_interaction_score,
                "critical_events": surgical_context.critical_event_detection,
            },
            "realtime": {
                "tier": realtime_perf.tier,
                "score": realtime_perf.score,
                "avg_latency_ms": realtime_perf.avg_latency_ms,
            },
            "reasoning_quality": reasoning_quality,
        },
        "composite_score": composite,
        "agent_trace": {
            "reasoning_steps": len(predictions.reasoning_trace),
            "tool_switches": len(predictions.tool_switches),
            "recovery_events": len(predictions.failure_recovery_events),
            "checkpoints": len(predictions.quality_checkpoints),
        }
    }


def run_demo(scenarios: List[str] = None):
    """Run demo for specified scenarios."""
    
    print("\n" + "="*60)
    print("🏥 SURGAGENT-TRACK END-TO-END DEMO")
    print("="*60)
    print("Testing AI agents on surgical instrument tracking")
    print("Evaluating: Accuracy + Reasoning + Adaptation + Context")
    print("="*60)
    
    if scenarios is None or "all" in scenarios:
        scenarios = list(DEMO_SCENARIOS.keys())
    
    results = []
    for scenario_name in scenarios:
        if scenario_name not in DEMO_SCENARIOS:
            print(f"\n⚠️  Unknown scenario: {scenario_name}")
            continue
        
        scenario = DEMO_SCENARIOS[scenario_name]
        result = evaluate_scenario(scenario)
        results.append(result)
    
    # Summary
    print("\n" + "="*60)
    print("📋 DEMO SUMMARY")
    print("="*60)
    print(f"{'Scenario':<25} {'Difficulty':<10} {'Composite':<10} {'Status':<10}")
    print("-"*60)
    
    for result in results:
        # Find the scenario by matching name
        scenario = None
        for key, s in DEMO_SCENARIOS.items():
            if s.name == result["scenario"]:
                scenario = s
                break
        
        if scenario:
            status = "✅ PASS" if scenario.expected_score_range[0] <= result["composite_score"] <= scenario.expected_score_range[1] else "⚠️ CHECK"
        else:
            status = "?"
        
        print(f"{result['scenario']:<25} {result['difficulty']:<10} {result['composite_score']:.3f}      {status}")
    
    print("-"*60)
    avg_score = sum(r["composite_score"] for r in results) / len(results)
    print(f"{'AVERAGE':<25} {'':<10} {avg_score:.3f}")
    print("="*60)
    
    # Save results
    output_path = Path(__file__).parent / "demo_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n📁 Results saved to: {output_path}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SurgAgent-Track End-to-End Demo")
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        help="Scenario to run: all, basic, adaptive, failure_recovery, high_performance"
    )
    args = parser.parse_args()
    
    scenarios = [args.scenario] if args.scenario != "all" else None
    run_demo(scenarios)
