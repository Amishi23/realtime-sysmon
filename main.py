"""
Real-Time System Monitor - Backend Entry Point
FastAPI + WebSocket + AI Prediction Pipeline
"""
import asyncio
import json
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from collector import MetricsCollector
from predictor import PredictionPipeline
from storage import MetricsStorage

app = FastAPI(title="System Monitor API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

collector = MetricsCollector()
pipeline  = PredictionPipeline()
storage   = MetricsStorage()

# ── REST endpoints ────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": time.time()}

@app.get("/api/metrics/history")
def get_history(limit: int = 300):
    """Return recent metrics for dashboard pre-load."""
    return storage.get_recent(limit)

@app.get("/api/metrics/summary")
def get_summary():
    """Statistical summary of stored metrics."""
    return storage.get_summary()

@app.get("/api/predictions/report")
def get_prediction_report():
    """Latest prediction state from the ML pipeline."""
    return pipeline.get_report()

# ── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/ws/metrics")
async def metrics_websocket(websocket: WebSocket):
    await websocket.accept()
    print("[WS] Client connected")
    try:
        while True:
            metrics = collector.collect()
            storage.save(metrics)

            predictions = pipeline.update(metrics)
            payload = {**metrics, "predictions": predictions}

            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        print(f"[WS] Error: {e}")
