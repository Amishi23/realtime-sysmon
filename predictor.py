"""
AI Prediction Pipeline
─────────────────────
Four independent ML models running in real-time:

  1. AnomalyDetector    — Isolation Forest detects unusual resource patterns
  2. SpikeForecaster    — Linear regression predicts CPU/RAM spikes N steps ahead
  3. TrendClassifier    — Classifies current trend: stable / rising / critical
  4. FailureRiskScorer  — Composite risk score combining all signals

All models auto-train on the rolling window; no pre-training required.
"""

import time
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ── Config ────────────────────────────────────────────────────────────────────

WINDOW_SIZE    = 120   # seconds of history to keep (2 min rolling window)
MIN_SAMPLES    = 20    # min samples before models start predicting
FORECAST_STEPS = 15    # how many seconds ahead to forecast


# ── Data model ───────────────────────────────────────────────────────────────

@dataclass
class MetricWindow:
    """Fixed-size rolling window for a single metric."""
    maxlen: int
    values: deque = field(default_factory=deque)

    def push(self, v: float):
        self.values.append(v)
        if len(self.values) > self.maxlen:
            self.values.popleft()

    def to_array(self) -> np.ndarray:
        return np.array(self.values)

    def __len__(self):
        return len(self.values)


# ── Model 1: Anomaly Detector ─────────────────────────────────────────────────

class AnomalyDetector:
    """
    Isolation Forest trained on [cpu, memory, net_recv] features.
    Retrained every 30 seconds on the rolling window.
    """
    def __init__(self):
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.05,   # expect ~5% anomalies
            random_state=42,
            warm_start=False,
        )
        self._last_trained = 0
        self._trained = False
        self._scaler = StandardScaler()

    def _feature_vector(self, cpu: float, mem: float, net: float) -> np.ndarray:
        return np.array([[cpu, mem, net]])

    def fit(self, X: np.ndarray):
        self._scaler.fit(X)
        Xs = self._scaler.transform(X)
        self.model.fit(Xs)
        self._trained = True
        self._last_trained = time.time()

    def predict(self, cpu: float, mem: float, net: float) -> dict:
        if not self._trained:
            return {"is_anomaly": False, "score": 0.0, "confidence": 0.0}

        fv = self._feature_vector(cpu, mem, net)
        fvs = self._scaler.transform(fv)

        label = self.model.predict(fvs)[0]          # +1 normal, -1 anomaly
        score = self.model.decision_function(fvs)[0] # lower = more anomalous

        # Normalise score to [0, 1] confidence (higher = more confident anomaly)
        confidence = max(0.0, min(1.0, -score * 2))

        return {
            "is_anomaly": bool(label == -1),
            "score": round(float(score), 4),
            "confidence": round(float(confidence), 3),
        }

    @property
    def needs_retraining(self) -> bool:
        return time.time() - self._last_trained > 30


# ── Model 2: Spike Forecaster ─────────────────────────────────────────────────

class SpikeForecaster:
    """
    Ridge regression on lagged features to forecast metric value N steps ahead.
    Trained separately for CPU and memory.
    """
    LAG = 5   # use last N values as features

    def __init__(self, name: str):
        self.name = name
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge",  Ridge(alpha=1.0)),
        ])
        self._trained = False

    def _make_features(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Create (X, y) pairs from time series using lag features."""
        X, y = [], []
        for i in range(self.LAG, len(arr) - FORECAST_STEPS):
            X.append(arr[i - self.LAG:i])
            y.append(arr[i + FORECAST_STEPS])
        return np.array(X), np.array(y)

    def fit(self, arr: np.ndarray):
        if len(arr) < self.LAG + FORECAST_STEPS + 5:
            return
        X, y = self._make_features(arr)
        if len(X) < 5:
            return
        self.model.fit(X, y)
        self._trained = True

    def predict(self, arr: np.ndarray) -> Optional[float]:
        if not self._trained or len(arr) < self.LAG:
            return None
        x = arr[-self.LAG:].reshape(1, -1)
        val = float(self.model.predict(x)[0])
        return round(max(0.0, min(100.0, val)), 1)

    def forecast_series(self, arr: np.ndarray) -> list[float]:
        """Iteratively forecast the next FORECAST_STEPS values."""
        if not self._trained or len(arr) < self.LAG:
            return []
        window = list(arr[-self.LAG:])
        preds = []
        # Use a simple linear extrapolation for the multi-step series
        # (single-step Ridge model gives us the endpoint; fill with linear interp)
        endpoint = self.predict(arr)
        if endpoint is None:
            return []
        start = arr[-1]
        for i in range(1, FORECAST_STEPS + 1):
            v = start + (endpoint - start) * (i / FORECAST_STEPS)
            preds.append(round(max(0.0, min(100.0, v)), 1))
        return preds


# ── Model 3: Trend Classifier ─────────────────────────────────────────────────

class TrendClassifier:
    """
    Rule-based + regression slope classifier.
    Returns: stable | rising | falling | volatile | critical
    """
    THRESHOLDS = {
        "cpu":    {"warning": 70, "critical": 90},
        "memory": {"warning": 75, "critical": 90},
        "disk":   {"warning": 80, "critical": 95},
    }

    def classify(self, name: str, arr: np.ndarray) -> dict:
        if len(arr) < 5:
            return {"trend": "unknown", "slope": 0.0, "level": "normal"}

        # Linear slope over recent 30 samples
        recent = arr[-30:] if len(arr) >= 30 else arr
        x = np.arange(len(recent)).reshape(-1, 1)
        slope = float(LinearRegression().fit(x, recent).coef_[0])

        current = float(arr[-1])
        thresh = self.THRESHOLDS.get(name, {"warning": 75, "critical": 90})

        # Determine level
        if current >= thresh["critical"]:
            level = "critical"
        elif current >= thresh["warning"]:
            level = "warning"
        else:
            level = "normal"

        # Determine trend direction
        std = float(np.std(recent))
        if std > 10:
            trend = "volatile"
        elif slope > 0.5:
            trend = "rising"
        elif slope < -0.5:
            trend = "falling"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "slope": round(slope, 3),
            "level": level,
            "current": round(current, 1),
            "std_dev": round(std, 2),
        }


# ── Model 4: Failure Risk Scorer ──────────────────────────────────────────────

class FailureRiskScorer:
    """
    Composite risk score [0–100] combining:
      - Current resource levels (weighted)
      - Anomaly confidence
      - Rising trend pressure
      - Forecast headroom
    """
    WEIGHTS = {"cpu": 0.35, "memory": 0.35, "disk": 0.20, "anomaly": 0.10}

    def score(
        self,
        cpu: float,
        memory: float,
        disk: float,
        anomaly_confidence: float,
        cpu_forecast: Optional[float],
        mem_forecast: Optional[float],
        cpu_trend: str,
        mem_trend: str,
    ) -> dict:
        # Sigmoid-like pressure for each metric
        def pressure(v: float) -> float:
            if v < 50:   return v * 0.3
            if v < 75:   return 15 + (v - 50) * 1.2
            if v < 90:   return 45 + (v - 75) * 2.5
            return 82.5 + (v - 90) * 1.75

        cpu_p  = pressure(cpu)
        mem_p  = pressure(memory)
        disk_p = pressure(disk)

        base_score = (
            self.WEIGHTS["cpu"]    * cpu_p +
            self.WEIGHTS["memory"] * mem_p +
            self.WEIGHTS["disk"]   * disk_p +
            self.WEIGHTS["anomaly"] * (anomaly_confidence * 100)
        )

        # Bonus pressure from forecasted spikes
        if cpu_forecast and cpu_forecast > cpu + 10:
            base_score += 5
        if mem_forecast and mem_forecast > memory + 10:
            base_score += 5

        # Trend multiplier
        trend_bonus = sum([
            4 if t == "rising"   else
            8 if t == "volatile" else 0
            for t in [cpu_trend, mem_trend]
        ])
        base_score += trend_bonus

        final = round(min(100.0, base_score), 1)

        if final >= 75:  label = "high"
        elif final >= 45: label = "moderate"
        else:             label = "low"

        return {"score": final, "risk_level": label}


# ── Main Pipeline ─────────────────────────────────────────────────────────────

class PredictionPipeline:
    def __init__(self):
        self.anomaly_detector   = AnomalyDetector()
        self.cpu_forecaster     = SpikeForecaster("cpu")
        self.mem_forecaster     = SpikeForecaster("memory")
        self.trend_classifier   = TrendClassifier()
        self.risk_scorer        = FailureRiskScorer()

        # Rolling windows
        self.cpu_window  = MetricWindow(WINDOW_SIZE)
        self.mem_window  = MetricWindow(WINDOW_SIZE)
        self.disk_window = MetricWindow(WINDOW_SIZE)
        self.net_window  = MetricWindow(WINDOW_SIZE)

        self._sample_count = 0
        self._last_report  = {}

    def update(self, metrics: dict) -> dict:
        cpu  = metrics["cpu"]["percent"]
        mem  = metrics["memory"]["percent"]
        disk = metrics["disk"]["percent"]
        net  = metrics["network"]["recv_kbps"]

        # Push to windows
        self.cpu_window.push(cpu)
        self.mem_window.push(mem)
        self.disk_window.push(disk)
        self.net_window.push(net)
        self._sample_count += 1

        if self._sample_count < MIN_SAMPLES:
            return {"status": "warming_up", "samples_needed": MIN_SAMPLES - self._sample_count}

        cpu_arr  = self.cpu_window.to_array()
        mem_arr  = self.mem_window.to_array()
        disk_arr = self.disk_window.to_array()
        net_arr  = self.net_window.to_array()

        # ── Train models (on schedule) ────────────────────────────────────────
        if self.anomaly_detector.needs_retraining:
            X = np.column_stack([cpu_arr, mem_arr, net_arr])
            self.anomaly_detector.fit(X)
            self.cpu_forecaster.fit(cpu_arr)
            self.mem_forecaster.fit(mem_arr)

        # ── Run inference ─────────────────────────────────────────────────────
        anomaly = self.anomaly_detector.predict(cpu, mem, net)

        cpu_trend  = self.trend_classifier.classify("cpu",    cpu_arr)
        mem_trend  = self.trend_classifier.classify("memory", mem_arr)
        disk_trend = self.trend_classifier.classify("disk",   disk_arr)

        cpu_forecast_val    = self.cpu_forecaster.predict(cpu_arr)
        mem_forecast_val    = self.mem_forecaster.predict(mem_arr)
        cpu_forecast_series = self.cpu_forecaster.forecast_series(cpu_arr)
        mem_forecast_series = self.mem_forecaster.forecast_series(mem_arr)

        risk = self.risk_scorer.score(
            cpu=cpu, memory=mem, disk=disk,
            anomaly_confidence=anomaly["confidence"],
            cpu_forecast=cpu_forecast_val,
            mem_forecast=mem_forecast_val,
            cpu_trend=cpu_trend["trend"],
            mem_trend=mem_trend["trend"],
        )

        report = {
            "status":    "active",
            "timestamp": time.time(),
            "anomaly":   anomaly,
            "trends": {
                "cpu":    cpu_trend,
                "memory": mem_trend,
                "disk":   disk_trend,
            },
            "forecast": {
                "cpu_next_15s":    cpu_forecast_val,
                "memory_next_15s": mem_forecast_val,
                "cpu_series":      cpu_forecast_series,
                "memory_series":   mem_forecast_series,
                "horizon_seconds": FORECAST_STEPS,
            },
            "risk": risk,
            "meta": {
                "samples_collected": self._sample_count,
                "window_size":       len(self.cpu_window),
            },
        }
        self._last_report = report
        return report

    def get_report(self) -> dict:
        return self._last_report
