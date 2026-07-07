# drift_detector.py
import statistics, time
from collections import deque
from dataclasses import dataclass
from enum import Enum

class AlertLevel(Enum):
    OK      = "ok"
    WARNING = "warning"
    CRITICAL = "critical"

@dataclass
class DriftAlert:
    metric: str
    current_value: float
    baseline_value: float
    change_pct: float
    level: AlertLevel
    message: str

class DriftDetector:
    def __init__(self, baseline: dict, window_size: int = 50):
        """
        baseline: your known-good metric values from Lab 1 golden dataset
        window_size: how many recent requests to compare against baseline
        """
        self.baseline = baseline
        self.window_size = window_size
        self.metric_windows = {
            "faithfulness": deque(maxlen=window_size),
            "relevancy":    deque(maxlen=window_size),
            "latency_ms":   deque(maxlen=window_size),
        }
        # Alert thresholds (tune for your use case)
        self.thresholds = {
            "faithfulness": {"warning": -0.05, "critical": -0.10},  # drops of 5% / 10%
            "relevancy":    {"warning": -0.05, "critical": -0.10},
            "latency_ms":   {"warning":  0.20, "critical":  0.50},  # increases of 20% / 50%
        }

    def ingest(self, faithfulness: float, relevancy: float, latency_ms: float):
        self.metric_windows["faithfulness"].append(faithfulness)
        self.metric_windows["relevancy"].append(relevancy)
        self.metric_windows["latency_ms"].append(latency_ms)

    def check(self) -> list[DriftAlert]:
        alerts = []
        for metric, window in self.metric_windows.items():
            if len(window) < 10:        # need minimum samples
                continue

            current = statistics.mean(window)
            baseline = self.baseline[metric]
            change_pct = (current - baseline) / baseline

            # For quality metrics: negative change is bad
            # For latency: positive change is bad
            is_quality = metric in ("faithfulness", "relevancy")
            thresholds = self.thresholds[metric]

            level = AlertLevel.OK
            if is_quality:
                if change_pct <= thresholds["critical"]:
                    level = AlertLevel.CRITICAL
                elif change_pct <= thresholds["warning"]:
                    level = AlertLevel.WARNING
            else:
                if change_pct >= thresholds["critical"]:
                    level = AlertLevel.CRITICAL
                elif change_pct >= thresholds["warning"]:
                    level = AlertLevel.WARNING

            if level != AlertLevel.OK:
                alerts.append(DriftAlert(
                    metric=metric,
                    current_value=round(current, 3),
                    baseline_value=baseline,
                    change_pct=round(change_pct * 100, 1),
                    level=level,
                    message=f"{metric} {'dropped' if is_quality else 'increased'} "
                            f"{abs(change_pct*100):.1f}% from baseline "
                            f"({baseline} → {current:.3f})"
                ))
        return alerts

# Simulate: baseline from your golden dataset eval
baseline = {
    "faithfulness": 0.91,
    "relevancy":    0.88,
    "latency_ms":   820.0,
}

detector = DriftDetector(baseline=baseline, window_size=20)

# Simulate 30 requests — quality slowly degrades after request 15
import random
random.seed(42)
print("Simulating 30 requests with quality drift after request 15...\n")
for i in range(30):
    if i < 15:
        faith  = random.gauss(0.91, 0.03)
        relev  = random.gauss(0.88, 0.03)
        latency = random.gauss(820, 50)
    else:
        # Simulate degradation — model update went wrong
        faith  = random.gauss(0.78, 0.04)
        relev  = random.gauss(0.75, 0.04)
        latency = random.gauss(1100, 80)

    detector.ingest(
        faithfulness=max(0, min(1, faith)),
        relevancy=max(0, min(1, relev)),
        latency_ms=max(0, latency)
    )

    alerts = detector.check()
    if alerts:
        for alert in alerts:
            icon = "🚨" if alert.level == AlertLevel.CRITICAL else "⚠️"
            print(f"Request {i+1:2d} — {icon} {alert.level.value.upper()}: {alert.message}")
    else:
        print(f"Request {i+1:2d} — OK")