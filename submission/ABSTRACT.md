# SurgAgent-Track: Competition Abstract

## Benchmark Overview

**SurgAgent-Track** is an agentic benchmark that evaluates AI systems on their ability to intelligently track surgical instruments in laparoscopic video. Unlike traditional computer vision benchmarks that measure only detection accuracy, SurgAgent-Track tests whether AI agents can **reason, adapt, and recover** in safety-critical surgical scenarios.

**Key Innovation:** Our benchmark implements Anthropic's best practices for agent evaluations including multi-trial statistical analysis, pass@k and pass^k metrics, and outcome-focused grading.

## The Problem

Approximately 1,500 patients per year in the United States are harmed by retained surgical instruments—tools accidentally left inside the body during surgery. Current surgical AI fails because:
- It cannot adapt when smoke or blood obscures the field
- It cannot explain why it lost track of an instrument
- It cannot recover from tracking failures autonomously

## What SurgAgent-Track Evaluates

### Six-Dimensional Scoring

| Dimension | Weight | What It Measures |
|-----------|--------|------------------|
| **HOTA** | 35% | Tracking accuracy (Higher Order Tracking Accuracy) |
| **mAP** | 25% | Detection precision across instrument types |
| **Surgical Context** | 15% | Clinical plausibility of predictions |
| **Real-time Performance** | 10% | Speed tiers for practical use (<50ms, <200ms, <500ms) |
| **Reasoning Quality** | 10% | Explainability and decision logging |
| **Improvement** | 5% | Ability to learn from feedback |

### Agentic Capabilities Tested

1. **Multi-stage reasoning**: Agents must explain their detection and tracking decisions
2. **Adaptive tool selection**: Switch strategies when scene conditions change
3. **Failure recovery**: Detect and recover from track losses
4. **Clinical awareness**: Predictions must align with surgical workflow

## Dataset

SurgAgent-Track uses **CholecTrack20**, a dataset of 20 real cholecystectomy (gallbladder removal) surgeries from the University Hospital of Strasbourg:
- 33 GB of high-resolution surgical video (1920×1080, 25 FPS)
- Expert annotations with per-frame bounding boxes and track IDs
- 7 instrument types: grasper, bipolar, hook, scissors, clipper, irrigator, specimen bag
- Annotated surgical phases and scene challenges (smoke, blood, occlusion)

## Technical Implementation

### A2A Protocol Compliance
SurgAgent-Track is fully compatible with the Agent-to-Agent (A2A) protocol:
- Green agent serves assessments via `/.well-known/agent-card.json`
- Purple agents submit predictions with reasoning traces
- Evaluation returns composite scores with feedback hints

### Real Metrics
All metrics are computed using established academic implementations:
- **HOTA**: Luiten et al., IJCV 2021
- **MOTA/MOTP**: CLEAR MOT (Bernardin & Stiefelhagen, 2008)
- **IDF1**: Ristani et al., ECCV 2016

### Baseline Tracker
We provide a Gemini-powered baseline tracker that:
- Analyzes surgical frames using Google Gemini Vision API
- Achieves 98% instrument counting accuracy on test frames
- Logs full reasoning traces for explainability evaluation

## Innovation

SurgAgent-Track addresses gaps in existing benchmarks:
1. **Domain-specific**: First agentic benchmark for surgical AI
2. **Safety-critical**: Tests failure handling in high-stakes scenarios
3. **Multi-dimensional**: Goes beyond accuracy to measure reasoning and adaptation
4. **Real data**: Uses actual surgical video, not synthetic scenes

## Impact

Winning agents on SurgAgent-Track will demonstrate capabilities directly transferable to clinical systems, potentially reducing surgical errors and improving patient safety.

---

**Repository:** [github.com/[YOUR-ORG]/surgagent-track](https://github.com/[YOUR-ORG]/surgagent-track)  
**Docker Image:** `ghcr.io/[YOUR-ORG]/surgagent-track:latest`  
**Track:** Healthcare Agent (Nebius)
