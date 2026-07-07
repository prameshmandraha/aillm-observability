# dashboard.py
import time, os, statistics
from collections import deque
from online_scorer import OnlineScorer
from drift_detector import DriftDetector, AlertLevel

class ObservabilityDashboard:
    def __init__(self):
        self.scorer = OnlineScorer(window_size=100)
        self.detector = DriftDetector(
            baseline={"faithfulness": 0.91, "relevancy": 0.88, "latency_ms": 820},
            window_size=50
        )
        self.total_requests = 0
        self.total_cost = 0.0
        self.alert_history = []

    def process(self, request_id: str, question: str, context: str):
        score = self.scorer.handle_request(request_id, question, context)
        self.detector.ingest(score.faithfulness, score.relevancy, score.latency_ms)
        self.total_requests += 1
        self.total_cost += score.cost_usd

        alerts = self.detector.check()
        if alerts:
            self.alert_history.extend(alerts)

        return score, alerts

    def render(self):
        os.system("cls" if os.name == "nt" else "clear")
        metrics = self.scorer.get_live_metrics()
        alerts = self.detector.check()

        print("=" * 52)
        print("  LLM Observability Dashboard")
        print(f"  {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 52)

        print("\n  Quality (rolling 100 requests)")
        print(f"  Faithfulness  : {self._bar(metrics.get('avg_faithfulness', 0))} {metrics.get('avg_faithfulness', 0):.3f}")
        print(f"  Relevancy     : {self._bar(metrics.get('avg_relevancy', 0))} {metrics.get('avg_relevancy', 0):.3f}")

        print("\n  Performance")
        print(f"  Avg latency   : {metrics.get('avg_latency_ms', 0):.0f}ms")
        print(f"  p95 latency   : {metrics.get('p95_latency_ms', 0):.0f}ms")

        print("\n  Cost")
        print(f"  Total spend   : ${self.total_cost:.4f}")
        print(f"  Per query     : ${metrics.get('cost_per_query_usd', 0):.5f}")
        print(f"  Total requests: {self.total_requests}")

        print("\n  Alerts")
        if not alerts:
            print("  All metrics within baseline thresholds")
        for alert in alerts:
            icon = "CRITICAL" if alert.level == AlertLevel.CRITICAL else "WARNING "
            print(f"  [{icon}] {alert.message}")

        print("\n" + "=" * 52)

    def _bar(self, value: float, width: int = 20) -> str:
        filled = int(value * width)
        return "[" + "#" * filled + "." * (width - filled) + "]"

# Run the dashboard
dashboard = ObservabilityDashboard()
test_data = [
    ("req-001", "What is vector search?",
     "Vector search finds similar items by comparing embedding vectors in high-dimensional space."),
    ("req-002", "Explain model quantisation",
     "Quantisation reduces model precision from float32 to int8 to shrink size and speed inference."),
    ("req-003", "What is context window?",
     "A context window is the maximum number of tokens an LLM can process in a single inference call."),
]

print("Dashboard running — processing test requests...\n")
for i, (req_id, q, ctx) in enumerate(test_data):
    score, alerts = dashboard.process(req_id, q, ctx)
    print(f"Processed {req_id}: faith={score.faithfulness:.2f} "
          f"relev={score.relevancy:.2f} latency={score.latency_ms:.0f}ms")

dashboard.render()