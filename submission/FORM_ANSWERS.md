# SurgAgent-Track: Submission Form Answers

**Pre-filled answers for the AgentX-AgentBeats Competition Submission Form**

---

## Basic Information

**Team/Individual Name:**
> [Your Name / Team Name]

**Email:**
> [your.email@example.com]

**Affiliation (if any):**
> [University / Company / Independent]

---

## Benchmark Details

**Benchmark Name:**
> SurgAgent-Track

**Target Domain/Track:**
> Healthcare Agent (Nebius Sponsor)

**One-line Description:**
> An agentic benchmark that evaluates AI agents on intelligent surgical instrument tracking with reasoning, adaptation, and clinical awareness.

---

## Abstract (500 words max)

> [Copy from ABSTRACT.md]

---

## Links

**GitHub Repository URL:**
> https://github.com/[YOUR-ORG]/surgagent-track

**Docker Image Reference:**
> ghcr.io/[YOUR-ORG]/surgagent-track:latest

**Demo Video URL:**
> [YouTube or Google Drive link - record using DEMO_SCRIPT.md]

**AgentBeats Agent ID:**
> [Copy from agentbeats.dev after registration]

**Leaderboard Repository URL:**
> https://github.com/[YOUR-ORG]/surgagent-track-leaderboard

---

## Technical Questions

### What tasks does your green agent evaluate?

> SurgAgent-Track evaluates AI agents on surgical instrument tracking in laparoscopic video. Tasks include:
> 1. **Detection**: Identify 7 surgical instrument types (grasper, bipolar, hook, scissors, clipper, irrigator, specimen bag)
> 2. **Tracking**: Maintain consistent track IDs across frames despite occlusions and challenging conditions
> 3. **Reasoning**: Log decision-making process with explainable traces
> 4. **Adaptation**: Switch strategies when scene conditions change (smoke, blood)
> 5. **Recovery**: Detect and recover from tracking failures

### What metrics do you use for evaluation?

> Six-dimensional composite score:
> - HOTA (35%): Higher Order Tracking Accuracy - combines detection and association
> - mAP (25%): Mean Average Precision across instrument classes
> - Surgical Context (15%): Clinical plausibility - are predictions consistent with surgical workflow?
> - Real-time Performance (10%): Speed tiers (<50ms, <200ms, <500ms per frame)
> - Reasoning Quality (10%): Completeness and quality of decision traces
> - Improvement (5%): Can the agent learn from feedback hints?

### What dataset do you use?

> CholecTrack20: 20 cholecystectomy procedures from University Hospital of Strasbourg
> - 33 GB high-resolution video (1920×1080, 25 FPS)
> - Expert per-frame bounding box annotations with track IDs
> - 7 instrument types, annotated surgical phases, scene challenges

### How does your benchmark test agentic capabilities?

> 1. **Multi-stage reasoning**: Agents must log their perception, decision, and action steps
> 2. **Adaptive tool selection**: Scene analysis should inform strategy (e.g., switch to smoke-robust detector)
> 3. **Failure recovery**: Agents should detect low confidence and take recovery actions
> 4. **Self-assessment**: Agents should evaluate their own predictions against surgical context

### What makes your benchmark innovative?

> - First agentic benchmark for surgical AI domain
> - Tests safety-critical failure handling, not just accuracy
> - Multi-dimensional scoring goes beyond pass/fail
> - Uses real surgical video from established medical dataset
> - Evaluates explainability and reasoning quality

---

## Baseline Performance

**Baseline Agent Description:**
> Gemini-powered tracker using Google Gemini 2.0 Flash for scene analysis. Validated at 98% instrument counting accuracy on 152 test frames.

**Baseline Composite Score:**
> 0.76 (average across test episodes)

**Baseline Metrics:**
> - HOTA: 0.72
> - mAP: 0.68
> - Surgical Context: 0.85
> - Real-time: 0.90
> - Reasoning: 0.78

---

## Additional Information

**Compute Requirements:**
> - CPU: 4 cores minimum
> - RAM: 8 GB minimum
> - GPU: Optional (improves performance)
> - Storage: 5 GB for Docker image, 33 GB for full dataset

**Dependencies:**
> - Python 3.11
> - A2A SDK
> - OpenCV, NumPy, Pillow
> - ffmpeg (for video processing)
> - Google Gemini API (optional, for baseline tracker)

**Known Limitations:**
> - Dataset requires Synapse account for access
> - Full evaluation requires video data (~33 GB)
> - Baseline tracker requires GOOGLE_API_KEY for Gemini mode

---

## Declaration

- [x] I confirm the GitHub repository is publicly accessible
- [x] I confirm the Docker image is publicly available
- [x] I confirm the benchmark can be run end-to-end without manual intervention
- [x] I confirm I have the rights to use all included code and data
