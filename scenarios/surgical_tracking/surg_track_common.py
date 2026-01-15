"""
Common models and utilities for SurgAgent-Track benchmark.

Shared between green agent (judge) and purple agents (trackers).
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Literal
from a2a.types import AgentCard


class EpisodeMetadata(BaseModel):
    """Metadata for a surgical video episode."""
    id: str
    difficulty: int = Field(ge=1, le=3, description="1=easy, 2=medium, 3=hard")
    fps: int = 30
    num_frames: int
    duration_sec: int
    tool_types: List[str]
    scene_challenges: List[str] = Field(
        default_factory=list,
        description="Visual challenges: smoke, bleeding, occlusion, etc."
    )


class BoundingBox(BaseModel):
    """Bounding box in COCO format: [x, y, width, height]."""
    x: float
    y: float
    w: float
    h: float
    
    def to_list(self) -> List[float]:
        return [self.x, self.y, self.w, self.h]


class Instrument(BaseModel):
    """Single instrument instance in a frame."""
    track_id: int
    tool_type: str
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)


class FramePrediction(BaseModel):
    """Tracking predictions for a single frame."""
    frame: int
    instruments: List[Instrument]
    confidence: Optional[float] = Field(
        default=None,
        description="Overall confidence for this frame"
    )


# =============================================================================
# Enhancement 1: Multi-Stage Reasoning Pipeline Models
# =============================================================================

class ReasoningStep(BaseModel):
    """A single step in the agent's reasoning process."""
    stage: Literal["scene_analysis", "tool_selection", "tracking", "quality_check", "replanning", "validation"]
    timestamp_ms: int
    action: str = Field(description="What the agent did")
    reasoning: str = Field(description="Why the agent made this decision")
    inputs: Optional[Dict] = Field(default=None, description="Input data for this step")
    outputs: Optional[Dict] = Field(default=None, description="Output/result of this step")


class ToolSwitch(BaseModel):
    """Records when and why the agent switched tools."""
    frame: int
    from_tool: str
    to_tool: str
    reason: Literal[
        "low_confidence", 
        "track_loss", 
        "scene_change", 
        "occlusion_detected",
        "performance_degradation",
        "initial_selection"
    ]
    confidence_before: float
    confidence_after: Optional[float] = None
    reasoning: str = Field(description="Detailed explanation for the switch")


class RecoveryEvent(BaseModel):
    """Tracks a failure recovery attempt."""
    frame: int
    failure_type: Literal[
        "track_loss",
        "id_switch_detected", 
        "detection_failure",
        "low_confidence",
        "occlusion"
    ]
    recovery_action: str = Field(description="What the agent did to recover")
    success: bool
    frames_to_recover: int = Field(description="How many frames until normal operation")
    tools_used: List[str]


class QualityCheckpoint(BaseModel):
    """Quality assessment at a decision point."""
    frame: int
    metrics: Dict[str, float] = Field(description="Current performance metrics")
    decision: Literal["continue", "replan", "switch_tool", "reinitialize"]
    threshold_used: float
    reasoning: str


class TrackingPrediction(BaseModel):
    """Complete tracking predictions for an episode with reasoning trace."""
    episode_id: str
    predictions: List[FramePrediction]
    tools_used: List[str] = Field(
        description="Names of detectors/trackers used"
    )
    agent_name: str = Field(default="unnamed_agent")
    
    # Enhancement 1: Multi-stage reasoning trace
    reasoning_trace: List[ReasoningStep] = Field(
        default_factory=list,
        description="Complete decision-making trace"
    )
    tool_switches: List[ToolSwitch] = Field(
        default_factory=list,
        description="When and why tools were switched"
    )
    failure_recovery_events: List[RecoveryEvent] = Field(
        default_factory=list,
        description="Failure recovery attempts"
    )
    quality_checkpoints: List[QualityCheckpoint] = Field(
        default_factory=list,
        description="Quality assessments at decision points"
    )
    confidence_scores: Dict[int, float] = Field(
        default_factory=dict,
        description="Per-frame confidence scores"
    )
    processing_time_ms: Optional[int] = Field(
        default=None,
        description="Total processing time in milliseconds"
    )


# =============================================================================
# Enhancement 2: Surgical Context-Aware Evaluation Models
# =============================================================================

class SurgicalPhase(BaseModel):
    """Surgical phase annotation."""
    phase: Literal[
        "preparation", "calot_triangle_dissection", "clipping_cutting",
        "gallbladder_dissection", "gallbladder_packaging", "cleaning_coagulation", "gallbladder_retraction"
    ]
    start_frame: int
    end_frame: int


class SurgicalContextScore(BaseModel):
    """Surgical context-aware evaluation scores."""
    phase_consistency: float = Field(
        ge=0.0, le=1.0,
        description="Does tracking align with surgical workflow phases?"
    )
    tool_interaction_score: float = Field(
        ge=0.0, le=1.0,
        description="Correct detection of tool-tool interactions"
    )
    critical_event_detection: float = Field(
        ge=0.0, le=1.0,
        description="Detection of bleeding, handoffs, unexpected tools"
    )
    phase_violations: int = Field(
        default=0,
        description="Number of tool presence violations per phase"
    )


class RealTimePerformance(BaseModel):
    """Real-time performance tier evaluation."""
    tier: Literal["tier1_realtime", "tier2_near_realtime", "tier3_offline"]
    avg_latency_ms: float
    max_latency_ms: float
    meets_realtime: bool = Field(description="<50ms average")
    score: float = Field(ge=0.0, le=1.0)


# =============================================================================
# Enhancement 3: Interactive Feedback Loop Models
# =============================================================================

class FeedbackHint(BaseModel):
    """A hint to help the agent improve."""
    hint_type: Literal[
        "low_confidence_frame",
        "suspected_id_switch",
        "missed_detection",
        "false_positive",
        "tool_suggestion"
    ]
    frames: List[int] = Field(description="Relevant frame numbers")
    message: str
    suggested_action: Optional[str] = None


class PartialScore(BaseModel):
    """Partial scoring result with hints for refinement."""
    episode_id: str
    round: int = Field(description="1 for initial, 2 for refined")
    partial_hota: float
    partial_map: float
    estimated_composite: float
    hints: List[FeedbackHint]
    refinement_allowed: bool
    max_refinements: int = 1


class SurgTrackMetrics(BaseModel):
    """Enhanced evaluation metrics for surgical tracking."""
    # Core tracking metrics
    hota: float = Field(description="Higher Order Tracking Accuracy")
    map: float = Field(description="Mean Average Precision (COCO-style)")
    idf1: float = Field(description="ID F1 Score")
    deta: Optional[float] = Field(default=None, description="Detection Accuracy")
    assa: Optional[float] = Field(default=None, description="Association Accuracy")
    
    # Enhancement 2: Surgical context metrics
    surgical_context: Optional[SurgicalContextScore] = Field(
        default=None,
        description="Surgical context-aware scores"
    )
    realtime_performance: Optional[RealTimePerformance] = Field(
        default=None,
        description="Real-time performance evaluation"
    )
    
    # Enhancement 1: Reasoning quality
    reasoning_quality: Optional[float] = Field(
        default=None,
        ge=0.0, le=1.0,
        description="Quality of agent's reasoning trace"
    )
    
    # Enhancement 3: Improvement tracking
    improvement_after_feedback: Optional[float] = Field(
        default=None,
        description="Score improvement after refinement round"
    )


class SurgTrackEval(BaseModel):
    """Enhanced evaluation result for a single episode."""
    episode_id: str
    difficulty: int
    metrics: SurgTrackMetrics
    
    # New composite scoring formula
    composite_score: float = Field(
        description=(
            "New formula: 0.35×HOTA + 0.25×mAP + 0.15×SurgicalContext + "
            "0.10×RealTimePerf + 0.10×ReasoningQuality + 0.05×Improvement"
        )
    )
    
    agent_success: bool = Field(
        description="Pass@1: did agent complete task successfully?"
    )
    winner: str = Field(description="Agent name")
    breakdown: Dict = Field(default_factory=dict)
    
    # Enhancement 3: Feedback tracking
    rounds_used: int = Field(default=1, description="Number of submission rounds")
    feedback_given: List[FeedbackHint] = Field(default_factory=list)



def surgtrack_agent_card(agent_name: str, agent_url: str) -> AgentCard:
    """
    Create A2A agent card for SurgAgent-Track green agent.
    
    Args:
        agent_name: Name of the agent
        agent_url: URL where agent is hosted
        
    Returns:
        A2A AgentCard describing the benchmark
    """
    from a2a.types import AgentSkill, AgentCapabilities
    
    skill = AgentSkill(
        id='surgical_instrument_tracking_benchmark',
        name='Surgical Instrument Tracking Benchmark',
        description=(
            'Evaluates AI agents on their ability to detect and track surgical tools '
            'in laparoscopic video using the CholecTrack20 dataset. '
            'Tests tool selection, failure recovery, and structured output generation.'
        ),
        tags=['medical', 'tracking', 'benchmark', 'surgical'],
        examples=['''{
  "participants": {
    "tracking_agent": "https://tracking-agent.example.com:443"
  },
  "config": {
    "episode_id": "medium_01",
    "difficulty": 2
  }
}''']
    )
    
    return AgentCard(
        name=agent_name,
        url=agent_url,
        version='1.0.0',
        description=(
            "SurgAgent-Track: An agentic benchmark for surgical instrument tracking. "
            "Evaluates AI agents on their ability to detect and track surgical tools "
            "in laparoscopic video using the CholecTrack20 dataset."
        ),
        default_input_modes=['text'],
        default_output_modes=['text'],
        capabilities=AgentCapabilities(streaming=True),
        skills=[skill],
    )


# Tool catalog for purple agents to choose from
TOOL_CATALOG = {
    "detectors": [
        {
            "name": "simple_detector",
            "type": "detector",
            "description": "Basic background subtraction detector",
            "speed": "fast",
            "accuracy": "low",
            "latency_hint_ms": 15
        },
        {
            "name": "yolov8_surgical",
            "type": "detector",
            "description": "YOLOv8 fine-tuned on surgical instruments",
            "speed": "medium",
            "accuracy": "high",
            "latency_hint_ms": 45
        },
        {
            "name": "advanced_detector",
            "type": "detector",
            "description": "Advanced two-stage detector with refinement",
            "speed": "slow",
            "accuracy": "very_high",
            "latency_hint_ms": 120
        }
    ],
    "trackers": [
        {
            "name": "simple_tracker",
            "type": "tracker",
            "description": "IoU-based tracker for simple scenarios",
            "requires": ["detector_output"],
            "latency_hint_ms": 5
        },
        {
            "name": "byte_track",
            "type": "tracker",
            "description": "ByteTrack algorithm - robust to occlusions",
            "requires": ["detector_output"],
            "latency_hint_ms": 20
        },
        {
            "name": "deep_sort",
            "type": "tracker",
            "description": "DeepSORT with appearance features",
            "requires": ["detector_output"],
            "latency_hint_ms": 35
        }
    ]
}
