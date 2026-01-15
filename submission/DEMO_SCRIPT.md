# SurgAgent-Track: Demo Video Script

**Duration:** 3 minutes maximum  
**Format:** Screen recording with voiceover

---

## 🎬 Scene Breakdown

### Opening (0:00 - 0:15)

**Visual:** SurgAgent-Track logo / title slide

**Script:**
> "Welcome to SurgAgent-Track, an agentic benchmark for surgical instrument tracking. In the next 3 minutes, I'll show you how our benchmark evaluates AI agents on their ability to intelligently track surgical instruments."

---

### The Problem (0:15 - 0:35)

**Visual:** Statistics slide or surgical video clip

**Script:**
> "Every year, 1,500 patients are harmed by retained surgical instruments. Current AI can detect instruments, but fails when conditions get challenging—like smoke or blood obscuring the view. More importantly, it can't explain what went wrong or adapt."

---

### What Makes It Agentic (0:35 - 1:00)

**Visual:** 6-dimension scoring diagram

**Script:**
> "SurgAgent-Track tests six dimensions, not just accuracy. We measure tracking precision with HOTA, but also surgical context awareness, real-time performance, reasoning quality, and the ability to improve from feedback. This tests whether AI can truly reason about surgical scenes."

---

### Architecture Demo (1:00 - 1:45)

**Visual:** Terminal showing green agent startup

**Action:** Run the following commands on screen:

```bash
# Start green agent
python scenarios/surgical_tracking/surg_track_judge.py

# Show agent card
curl http://localhost:9009/.well-known/agent-card.json | jq
```

**Script:**
> "Here's the green agent starting up. It loads 9 surgical video episodes from CholecTrack20. The agent card describes our benchmark capabilities and evaluation metrics."

**Visual:** Show agent card JSON

**Script:**
> "Purple agents connect via the A2A protocol, submit their predictions, and receive detailed scores across all six dimensions."

---

### Baseline Tracker Demo (1:45 - 2:20)

**Visual:** Show Gemini tracker processing

**Script:**
> "We provide a Gemini-powered baseline tracker that demonstrates what we expect from participating agents. It analyzes surgical frames, identifies instruments, detects challenges like smoke and occlusion, and logs its reasoning."

**Visual:** Show sample output

```
📊 Analyzing frame 526...
   Instruments: grasper (0.92), hook (0.87)
   Challenges: occlusion detected
   Strategy: smoke-robust detector selected
   Reasoning: "Low visibility, switching to advanced detector"
```

**Script:**
> "Notice the full reasoning trace—every decision is logged and evaluated. This transparency is what makes agents trustworthy for clinical use."

---

### Evaluation Results (2:20 - 2:45)

**Visual:** Results table

**Script:**
> "When we run evaluation, we compute real HOTA and mAP metrics using TrackEval—the same library used by MOTChallenge. We also score surgical context alignment and reasoning quality."

**Visual:** Show composite score breakdown

```
HOTA:            0.72
mAP:             0.68
Surgical Context: 0.85
Real-time:       0.90  
Reasoning:       0.78
─────────────────────
Composite Score: 0.76
```

---

### Closing (2:45 - 3:00)

**Visual:** Repository URL and links

**Script:**
> "SurgAgent-Track is the first agentic benchmark for surgical AI. It's built on real surgical video, uses real evaluation metrics, and tests what matters: can AI reason, adapt, and recover in safety-critical scenarios? Check out our repository and try it yourself."

**Visual:** 
- GitHub: github.com/[YOUR-ORG]/surgagent-track
- Docker: ghcr.io/[YOUR-ORG]/surgagent-track:latest

---

## 📹 Recording Tips

1. **Screen Resolution:** 1920×1080
2. **Font Size:** Increase terminal font for readability
3. **Audio:** Use external mic, minimize background noise
4. **Pacing:** Rehearse to stay under 3 minutes
5. **Edits:** Cut any pauses or errors in post

## ⬆️ Upload

1. Export as MP4 (H.264)
2. Upload to YouTube (unlisted) or Google Drive
3. Copy share link for submission form
