"""
Baseline Purple Agent for SurgAgent-Track Benchmark

This agent demonstrates basic interaction with the green agent.
It receives video episodes and returns simple tracking predictions.

For testing purposes - uses basic detection logic.
"""

import argparse
import asyncio
import logging
import json
from pathlib import Path
from typing import Dict, List

import uvicorn
from dotenv import load_dotenv

load_dotenv()

# Import A2A base classes
import sys
agentbeats_path = Path(__file__).parent.parent.parent.parent / "agentbeats-tutorial/src"
sys.path.insert(0, str(agentbeats_path))

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.server.agent_execution import AgentExecutor
from a2a.types import (
    AgentCard, AgentSkill, AgentCapabilities,
    TaskState, Part, TextPart, Message
)
from a2a.utils import new_agent_text_message

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("baseline_tracker")


class BaselineTrackerExecutor(AgentExecutor):
    """
    Baseline purple agent that receives tracking tasks from green agent.
    
    This demonstrates the basic flow:
    1. Receive task from green agent with video info
    2. "Process" video (simulated)
    3. Return tracking predictions
    """
    
    async def execute(
        self,
        context,
        event_queue
    ):
        """Handle incoming tracking task from green agent."""
        logger.info(f"Received task: {context}")
        
        # Get the message content
        message = context.message
        if not message or not message.parts:
            await event_queue.enqueue_event(
                new_agent_text_message("Error: No message content received")
            )
            return
        
        # Parse task from message
        task_text = ""
        for part in message.parts:
            if hasattr(part, 'root') and hasattr(part.root, 'text'):
                task_text = part.root.text
                break
        
        logger.info(f"Task content: {task_text[:200]}...")
        
        # Simulate processing
        await event_queue.enqueue_event(
            new_agent_text_message("🔄 Baseline Tracker: Processing video...")
        )
        
        await asyncio.sleep(1)  # Simulate processing time
        
        await event_queue.enqueue_event(
            new_agent_text_message("📊 Running YOLOv8 detector simulation...")
        )
        
        await asyncio.sleep(0.5)
        
        await event_queue.enqueue_event(
            new_agent_text_message("🔗 Running ByteTrack association...")
        )
        
        await asyncio.sleep(0.5)
        
        # Generate mock predictions
        predictions = self._generate_mock_predictions()
        
        # Return predictions
        result = {
            "status": "complete",
            "predictions": predictions,
            "tools_used": ["yolov8_surgical", "byte_track"],
            "processing_time_sec": 2.0,
            "note": "Baseline tracker - mock predictions for testing"
        }
        
        await event_queue.enqueue_event(
            new_agent_text_message(
                f"✅ Tracking complete!\n"
                f"  Frames processed: {len(predictions)}\n"
                f"  Tools used: yolov8_surgical, byte_track\n"
                f"  Response: {json.dumps(result, indent=2)[:500]}..."
            )
        )
        
        logger.info(f"Task complete, returning {len(predictions)} frame predictions")
    
    async def cancel(self, context, event_queue):
        """Handle task cancellation."""
        logger.info("Task cancelled")
        pass
    
    def _generate_mock_predictions(self, num_frames: int = 30) -> Dict:
        """
        Generate mock tracking predictions with full reasoning trace.
        
        Returns a complete TrackingPrediction-compatible dict with:
        - Frame predictions
        - Reasoning trace
        - Tool switches
        - Quality checkpoints
        - Confidence scores
        """
        import time
        start_time = int(time.time() * 1000)
        
        # Stage 1: Scene Analysis
        reasoning_trace = [
            {
                "stage": "scene_analysis",
                "timestamp_ms": start_time,
                "action": "Analyzed first 5 frames for scene characteristics",
                "reasoning": "Detected clear surgical field with good lighting, minimal smoke. Two instruments visible.",
                "inputs": {"frames_analyzed": 5, "resolution": "1920x1080"},
                "outputs": {"challenges": ["none"], "visibility": "good", "estimated_tools": 2}
            },
            {
                "stage": "tool_selection",
                "timestamp_ms": start_time + 50,
                "action": "Selected YOLOv8 detector and ByteTrack tracker",
                "reasoning": "Scene is clear with good visibility. YOLOv8 provides good accuracy. ByteTrack handles occlusions well.",
                "inputs": {"available_tools": ["simple_detector", "yolov8_surgical", "advanced_detector"]},
                "outputs": {"detector": "yolov8_surgical", "tracker": "byte_track"}
            }
        ]
        
        # Stage 2: Initial Tracking + Quality Checkpoints
        predictions = []
        confidence_scores = {}
        quality_checkpoints = []
        
        for frame in range(num_frames):
            # Simulate confidence variation
            base_conf = 0.90 if frame < 20 else 0.85
            conf1 = base_conf + (frame % 5) * 0.01
            conf2 = base_conf - (frame % 3) * 0.02
            
            instruments = [
                {
                    "track_id": 1,
                    "tool_type": "grasper",
                    "bbox": {"x": 100 + frame * 2, "y": 200, "w": 80, "h": 60},
                    "confidence": round(min(conf1, 0.98), 3)
                },
                {
                    "track_id": 2,
                    "tool_type": "bipolar",
                    "bbox": {"x": 400 + frame, "y": 300, "w": 70, "h": 50},
                    "confidence": round(max(conf2, 0.70), 3)
                }
            ]
            
            avg_conf = (instruments[0]["confidence"] + instruments[1]["confidence"]) / 2
            confidence_scores[frame] = round(avg_conf, 3)
            
            predictions.append({
                "frame": frame,
                "instruments": instruments,
                "confidence": round(avg_conf, 3)
            })
            
            # Quality checkpoint every 10 frames
            if frame > 0 and frame % 10 == 0:
                quality_checkpoints.append({
                    "frame": frame,
                    "metrics": {"avg_confidence": avg_conf, "track_continuity": 1.0},
                    "decision": "continue",
                    "threshold_used": 0.6,
                    "reasoning": f"Confidence {avg_conf:.2f} > threshold 0.6, continuing with current tools"
                })
        
        # Add tracking stage to reasoning trace
        reasoning_trace.append({
            "stage": "tracking",
            "timestamp_ms": start_time + 1500,
            "action": f"Processed {num_frames} frames with YOLOv8 + ByteTrack",
            "reasoning": "Maintained consistent tracking throughout episode. No significant failures.",
            "inputs": {"num_frames": num_frames},
            "outputs": {"tracks_created": 2, "id_switches": 0}
        })
        
        # Stage 4: Validation
        reasoning_trace.append({
            "stage": "validation",
            "timestamp_ms": start_time + 2000,
            "action": "Self-assessment of predictions",
            "reasoning": "All frames processed. Average confidence 0.87. No track losses detected.",
            "inputs": {"predictions": num_frames},
            "outputs": {"quality": "good", "estimated_hota": 0.75}
        })
        
        # Build complete response matching TrackingPrediction schema
        end_time = int(time.time() * 1000)
        
        return {
            "episode_id": "medium_01",  # Will be set by caller
            "predictions": predictions,
            "tools_used": ["yolov8_surgical", "byte_track"],
            "agent_name": "BaselineTracker",
            "reasoning_trace": reasoning_trace,
            "tool_switches": [],  # No switches in baseline (stable performance)
            "failure_recovery_events": [],  # No failures in mock
            "quality_checkpoints": quality_checkpoints,
            "confidence_scores": confidence_scores,
            "processing_time_ms": end_time - start_time
        }


def baseline_tracker_agent_card(agent_name: str, agent_url: str) -> AgentCard:
    """Create A2A agent card for baseline tracker."""
    skill = AgentSkill(
        id='track_surgical_instruments',
        name='Track Surgical Instruments',
        description=(
            'Detects and tracks surgical instruments in laparoscopic video. '
            'Uses YOLOv8 for detection and ByteTrack for association.'
        ),
        tags=['tracking', 'detection', 'surgical'],
        examples=['Process video and return tracking predictions']
    )
    
    return AgentCard(
        name=agent_name,
        url=agent_url,
        version='1.0.0',
        description=(
            "Baseline tracking agent for SurgAgent-Track benchmark. "
            "Demonstrates basic detection and tracking workflow."
        ),
        default_input_modes=['text'],
        default_output_modes=['text'],
        capabilities=AgentCapabilities(streaming=True),
        skills=[skill],
    )


async def main():
    parser = argparse.ArgumentParser(description="Run baseline tracker agent.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=9019, help="Port to bind")
    args = parser.parse_args()
    
    agent_url = f"http://{args.host}:{args.port}/"
    
    executor = BaselineTrackerExecutor()
    agent_card = baseline_tracker_agent_card("BaselineTracker", agent_url)
    
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
    )
    
    server = A2AStarletteApplication(
        agent_card=agent_card,
        http_handler=request_handler,
    )
    
    logger.info(f"Starting baseline tracker on {args.host}:{args.port}")
    logger.info(f"Agent URL: {agent_url}")
    
    config = uvicorn.Config(server.build(), host=args.host, port=args.port)
    uvicorn_server = uvicorn.Server(config)
    await uvicorn_server.serve()


if __name__ == '__main__':
    asyncio.run(main())
