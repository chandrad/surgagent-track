# SurgAgent-Track

**An Agentic Benchmark for Surgical Instrument Tracking**

[![A2A Protocol](https://img.shields.io/badge/Protocol-A2A%20v0.3-blue)](https://github.com/google/A2A)
[![Dataset](https://img.shields.io/badge/Dataset-CholecTrack20-green)](https://www.synapse.org/Synapse:syn53182642)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange)](LICENSE)

---

## 🎯 What is SurgAgent-Track?

SurgAgent-Track is a benchmark that tests whether AI systems can **intelligently** track surgical instruments — not just accurately, but with reasoning, adaptation, and clinical awareness.

### The Big Picture

```
┌─────────────────────────────────────────────────────────────────┐
│                     SurgAgent-Track                             │
│                                                                 │
│   📹 Surgical Video    →    🤖 AI Agent    →    📊 Evaluation   │
│   (CholecTrack20)           (Your Agent)        (6 Dimensions)  │
│                                                                 │
│   What We Test:                                                 │
│   ✓ Can your agent detect surgical instruments?                 │
│   ✓ Can it track them across frames?                           │
│   ✓ Can it explain its decisions?                              │
│   ✓ Can it recover from failures?                              │
│   ✓ Does it understand surgical context?                       │
│   ✓ Is it fast enough for real-time use?                       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/your-org/surgagent-track.git
cd surgagent-track
pip install -e .
```

### 2. Start the Green Agent (Evaluator)

```bash
python scenarios/surgical_tracking/surg_track_judge.py
# Server starts on http://127.0.0.1:9009
```

### 3. Check the Agent Card

```bash
curl http://127.0.0.1:9009/.well-known/agent-card.json
```

### 4. Run Baseline Purple Agent (Example)

```bash
python scenarios/surgical_tracking/baseline_tracker.py
# Runs on http://127.0.0.1:9019
```

---

## 📊 How Scoring Works

We evaluate agents on **6 dimensions**, not just accuracy:

| Metric | Weight | What It Measures |
|--------|--------|------------------|
| **HOTA** | 35% | Tracking accuracy |
| **mAP** | 25% | Detection recall |
| **Surgical Context** | 15% | Clinical workflow alignment |
| **Real-time Performance** | 10% | Speed (Tier 1: <50ms, Tier 2: <200ms) |
| **Reasoning Quality** | 10% | Decision explanation quality |
| **Improvement** | 5% | Learning from feedback |

**Composite Score** = Sum of weighted metrics (0-1 scale)

---

## 🏥 The Dataset: CholecTrack20

Real surgical videos from cholecystectomy (gallbladder removal) procedures.

| Property | Value |
|----------|-------|
| **Source** | University Hospital of Strasbourg |
| **Videos** | 20 procedures |
| **Size** | 33 GB |
| **Resolution** | 1920×1080 |
| **FPS** | 25-30 |
| **Instruments** | 7 types (grasper, bipolar, hook, scissors, clipper, irrigator, specimen bag) |

**Data Access**: [Synapse syn53182642](https://www.synapse.org/Synapse:syn53182642)

---

## 🧠 What Makes an Agent "Agentic"?

Your tracking agent should demonstrate:

### 1. Multi-Stage Reasoning
```python
# Your agent should log its decision process:
reasoning_trace = [
    ReasoningStep(stage="scene_analysis", action="Analyzed first 5 frames", ...),
    ReasoningStep(stage="tool_selection", action="Selected YOLOv8 + ByteTrack", ...),
    ReasoningStep(stage="tracking", action="Processed 900 frames", ...),
    ReasoningStep(stage="validation", action="Self-assessed predictions", ...),
]
```

### 2. Adaptive Tool Selection
```python
# When conditions change, switch strategies:
tool_switches = [
    ToolSwitch(
        frame=150,
        from_tool="simple_detector",
        to_tool="advanced_detector",
        reason="occlusion_detected",
        reasoning="Smoke detected, switching to smoke-robust detector"
    )
]
```

### 3. Failure Recovery
```python
# Handle problems gracefully:
failure_recovery_events = [
    RecoveryEvent(
        frame=200,
        failure_type="track_loss",
        recovery_action="Reinitialize tracker with higher IoU threshold",
        success=True,
        frames_to_recover=5
    )
]
```

---

## 📁 Project Structure

```
surgagent-track/
├── scenarios/surgical_tracking/
│   ├── surg_track_judge.py      # 🟢 Green agent (benchmark server)
│   ├── surg_track_common.py     # 📦 Shared data models
│   ├── surgical_context.py      # 🏥 Context-aware evaluation
│   └── baseline_tracker.py      # 🟣 Example purple agent
├── data/
│   ├── episodes/                # 🎬 Video clips (30s each)
│   └── annotations/             # 📝 Ground truth + metadata
├── scripts/
│   ├── download_cholectrack20_retry.py  # ⬇️ Dataset download
│   └── convert_cholectrack20_to_episodes.py  # 🔄 Data conversion
├── COMPETITION_SUBMISSION.md    # 📄 Full documentation
└── README.md                    # 👈 You are here
```

---

## 🔌 A2A Protocol

SurgAgent-Track follows the Agent-to-Agent (A2A) protocol:

```
Purple Agent                    Green Agent
     │                               │
     │  1. GET /agent-card.json      │
     │ ─────────────────────────────>│
     │                               │
     │  2. AgentCard response        │
     │ <─────────────────────────────│
     │                               │
     │  3. POST /a2a/v1/execute      │
     │     (TrackingPrediction)      │
     │ ─────────────────────────────>│
     │                               │
     │  4. EvalResult response       │
     │     (scores + feedback)       │
     │ <─────────────────────────────│
```

---

## 📈 Episodes Available

Currently 8 episodes extracted from CholecTrack20:

| Episode | Duration | Frames | Difficulty |
|---------|----------|--------|------------|
| medium_01 | 30s | 900 | Medium |
| medium_02 | 30s | 900 | Medium |
| medium_03 | 30s | 900 | Medium |
| medium_04 | 30s | 900 | Medium |
| medium_05 | 30s | 900 | Medium |
| medium_06 | 30s | 900 | Medium |
| medium_07 | 30s | 900 | Medium |
| medium_08 | 30s | 900 | Medium |

---

## 🛠️ For Developers

### Creating a Purple Agent

```python
from surg_track_common import TrackingPrediction, FramePrediction, Instrument

def my_tracker(video_path: str, metadata: dict) -> TrackingPrediction:
    predictions = []
    reasoning_trace = []
    
    # 1. Scene analysis
    reasoning_trace.append(ReasoningStep(
        stage="scene_analysis",
        action="Analyzed scene characteristics",
        reasoning="...",
        ...
    ))
    
    # 2. Tool selection (based on scene)
    detector = select_detector(scene_characteristics)
    tracker = select_tracker(scene_characteristics)
    
    # 3. Process frames
    for frame_idx, frame in enumerate(video):
        detections = detector.detect(frame)
        tracked = tracker.update(detections)
        predictions.append(FramePrediction(frame=frame_idx, instruments=tracked))
    
    # 4. Return with full trace
    return TrackingPrediction(
        episode_id=metadata["id"],
        predictions=predictions,
        tools_used=[detector.name, tracker.name],
        reasoning_trace=reasoning_trace,
        ...
    )
```

---

## 📜 License & Citation

**Code**: Apache 2.0  
**Dataset**: CC BY-NC-SA 4.0 (CholecTrack20)

```bibtex
@misc{surgagenttrack2024,
  title={SurgAgent-Track: An Agentic Benchmark for Surgical Instrument Tracking},
  author={AgentBeats Competition Team},
  year={2024},
  howpublished={\url{https://github.com/your-org/surgagent-track}}
}
```

---

## 🙏 Acknowledgments

- **CholecTrack20 Dataset**: CAMMA Research Group, IHU Strasbourg
- **A2A Protocol**: AgentBeats / Google
- **TrackEval**: Jonathon Luiten et al.

---

*Built for the AgentBeats Competition 2024*
