# SurgAgent-Track: Green Phase Submission

**AgentX-AgentBeats Competition - Phase 1 (Green Agent)**

**Deadline:** January 15, 2026  
**Track:** Healthcare Agent (Nebius Sponsor)

---

## 📋 Submission Checklist

### Required Materials

| # | Requirement | Status | Location |
|---|-------------|--------|----------|
| 1 | **Abstract** | ✅ Ready | [ABSTRACT.md](./ABSTRACT.md) |
| 2 | **Public GitHub Repository** | ⏳ Pending | `github.com/[YOUR-ORG]/surgagent-track` |
| 3 | **Baseline Purple Agent** | ✅ Ready | [baseline_tracker.py](../scenarios/surgical_tracking/baseline_tracker.py) |
| 4 | **Docker Image** | ✅ Ready | `ghcr.io/[YOUR-ORG]/surgagent-track:latest` |
| 5 | **AgentBeats Registration** | ⏳ Pending | [agentbeats.dev](https://agentbeats.dev) |
| 6 | **Demo Video** (≤3 min) | ⏳ Pending | [DEMO_SCRIPT.md](./DEMO_SCRIPT.md) |

---

## 📁 Submission Folder Contents

```
submission/
├── SUBMISSION.md           # This file - master checklist
├── ABSTRACT.md             # 500-word abstract for submission form
├── DEMO_SCRIPT.md          # 3-minute demo video script
├── FORM_ANSWERS.md         # Pre-filled form answers
├── TECHNICAL_SUMMARY.md    # Technical summary for judges
└── SCREENSHOTS/            # Key screenshots for demo
```

---

## 🚀 Before Submitting

### Step 1: Push to GitHub
```bash
cd surgagent-track
git add .
git commit -m "SurgAgent-Track: Green Phase Submission"
git push origin main
```

### Step 2: Build & Push Docker Image
```bash
# Wait for GitHub Actions to complete, or build manually:
docker build -t ghcr.io/[YOUR-ORG]/surgagent-track:latest .
docker push ghcr.io/[YOUR-ORG]/surgagent-track:latest
```

### Step 3: Register on AgentBeats
1. Go to [agentbeats.dev](https://agentbeats.dev)
2. Click "Register Agent"
3. Fill form with:
   - **Name:** SurgAgent-Track
   - **Docker Image:** `ghcr.io/[YOUR-ORG]/surgagent-track:latest`
   - **Type:** Green (Benchmark)
4. Copy Agent ID

### Step 4: Create Leaderboard Repository
1. Fork [agentbeats-leaderboard-template](https://github.com/RDI-Foundation/agentbeats-leaderboard-template)
2. Rename to `surgagent-track-leaderboard`
3. Configure per template instructions

### Step 5: Record Demo Video
- Follow [DEMO_SCRIPT.md](./DEMO_SCRIPT.md)
- Keep under 3 minutes
- Upload to YouTube (unlisted) or Google Drive

### Step 6: Submit Form
- URL: [Submission Form](https://docs.google.com/forms/d/e/1FAIpQLSdtqxWcGl2Qg5RPuNF2O3_N07uD0HMJpWBCwZWZbD3dxTuWmg/viewform)
- Use answers from [FORM_ANSWERS.md](./FORM_ANSWERS.md)

---

## ✅ Final Verification

Before submitting, verify:

- [ ] Docker image builds without errors
- [ ] Docker container starts and serves agent card on port 8080
- [ ] Agent card accessible at `/.well-known/agent-card.json`
- [ ] Baseline purple agent works with green agent
- [ ] Demo video shows complete workflow
- [ ] All links in submission form are accessible
- [ ] Repository is PUBLIC on GitHub

---

## 📞 Support

- **AgentBeats Documentation:** [docs.agentbeats.dev](https://docs.agentbeats.dev)
- **Competition Page:** [rdi.berkeley.edu/agentx-agentbeats](https://rdi.berkeley.edu/agentx-agentbeats)
- **Discord:** AgentBeats community channel
