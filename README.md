[LLM_Observability_README.md](https://github.com/user-attachments/files/29767330/LLM_Observability_README.md)
# 📊 LLM Evaluation & Observability — Measure What You Build

> How do you know your LLM is working? Most teams guess. This is how to know for certain.  
> Built with Python · Anthropic Claude · RAGAS metrics · Datadog-ready traces

![LLM Evaluation Pipeline](llm_eval_observability_architecture.png)

---

## The Problem

You deploy an LLM. It works great for the first week. Then, slowly, quality degrades. Your users complain. You don't know why.

**Because you're not measuring it.**

Most AI teams treat LLM quality like a black box — they either "seem fine" or they don't. That's not engineering. That's luck.

Production LLMs need the same rigor as any other system: SLOs, monitoring, alerting, and regression detection. This repo shows you exactly how to build that.

---

## What You'll Build

Four hands-on labs that take you from "does this work?" to "here's exactly where it's degrading and why."

### Lab 1 — Offline Evaluation with a Golden Dataset
Run your model against a fixed set of test questions before you ever touch production.

**What it measures:**
- **Faithfulness** — is every claim grounded in the source context?
- **Relevancy** — does it actually answer the question?
- **Similarity** — how close is it to the ideal answer?

**Input:**
```python
GOLDEN_DATASET = [
    {
        "question": "What is RAG?",
        "ideal_answer": "Retrieval-Augmented Generation combines retrieval + LLM generation",
        "context": "RAG decomposes into two steps: retrieve relevant docs, then generate with LLM...",
    },
    # ... more test cases
]
```

**Output:**
```
q001: faith=0.92 relev=0.88 sim=0.85 (1250ms)
q002: faith=0.91 relev=0.89 sim=0.79 (1180ms)
q003: faith=0.87 relev=0.85 sim=0.81 (1290ms)

=== Evaluation Summary ===
Questions evaluated : 3
Avg faithfulness   : 0.900
Avg relevancy      : 0.873
Avg similarity     : 0.817
Avg latency        : 1240ms
```

This is your regression suite — it runs on every model change.

---

### Lab 2 — Online Scoring: Measure Every Live Request
Deploy to production, then measure every single request in real-time.

**What it tracks:**
- **Faithfulness per query** — live quality score
- **Relevancy per query** — is it answering user questions?
- **Latency** — speed of response
- **Cost per query** — actual token spend per request
- **Rolling window metrics** — average across last 100 requests

**Output:**
```
req-001: faith=0.91 relev=0.89 latency=820ms cost=$0.00156
req-002: faith=0.88 relev=0.86 latency=795ms cost=$0.00142
req-003: faith=0.93 relev=0.91 latency=850ms cost=$0.00168

============================================================
Live metrics window (100 requests):
  requests_in_window: 100
  avg_faithfulness:   0.893
  avg_relevancy:      0.878
  avg_latency_ms:     821.4
  p95_latency_ms:     1250.3
  total_cost_usd:     0.1456
  cost_per_query_usd: 0.001456
```

This is what you show a CTO when they ask: *"Is the AI working right now?"*

---

### Lab 3 — Drift Detection: Catch Degradation Automatically
Quality doesn't fall off a cliff — it *drifts*. This lab detects that before your users do.

**How it works:**
1. Set a baseline (from Lab 1 evaluation)
2. Ingest live metrics (from Lab 2 scoring)
3. Alert when metrics drop below thresholds

**Alert thresholds:**
- Faithfulness drops > 5% → WARNING
- Faithfulness drops > 10% → CRITICAL
- Latency increases > 20% → WARNING
- Latency increases > 50% → CRITICAL

**Simulation output (degradation after request 15):**
```
Request 1-15  — OK (quality stable)
Request 16    — ⚠️  WARNING: faithfulness dropped 5.2% from baseline (0.91 → 0.86)
Request 18    — 🚨 CRITICAL: relevancy dropped 10.8% from baseline (0.88 → 0.78)
Request 20    — 🚨 CRITICAL: latency increased 35% from baseline (820ms → 1107ms)
```

This is your early warning system — catch model degradation in minutes, not weeks.

---

### Lab 4 — Live Dashboard: One-Page Quality View
Wire Labs 1-3 together into a console dashboard showing everything at a glance.

**Dashboard output:**
```
===========================================================
  LLM Observability Dashboard
  2026-06-30 20:45:12
===========================================================

  Quality (rolling 100 requests)
  Faithfulness  : #################### 0.893
  Relevancy     : ##################.. 0.878

  Performance
  Avg latency   : 821ms
  p95 latency   : 1250ms

  Cost
  Total spend   : $0.1456
  Per query     : $0.001456
  Total requests: 100

  Alerts
  All metrics within baseline thresholds

===========================================================
```

This is what you'd push to a Datadog dashboard or Grafana for 24/7 monitoring.

---

## Setup

```bash
# 1. Clone repo
git clone https://github.com/prameshmandraha/LLMObservability
cd LLMObservability

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install anthropic pandas scikit-learn python-dotenv

# 4. Set API key
echo ANTHROPIC_API_KEY=sk-ant-your-key-here > .env
```

**Run each lab:**
```bash
python eval_golden.py              # Lab 1: offline eval
python online_scorer.py            # Lab 2: live scoring
python drift_detector.py           # Lab 3: drift detection
python dashboard_standalone.py     # Lab 4: live dashboard
```

---

## How It Works: The Metrics

Three different ways to measure quality:

### Method 1: LLM-as-Judge (Current approach)
Claude Haiku subjectively scores each response. **Pros:** understands nuance. **Cons:** expensive, slow.

### Method 2: String Similarity (Fast)
TF-IDF vectorization + cosine similarity. Deterministic, free, instant. **Cons:** doesn't understand meaning.

### Method 3: RAGAS Metrics (Rigorous)
Extract claims from response, verify against context. Gold standard for RAG evaluation.

For production: use Method 2 (fast + cheap). For audits: use Method 3 (accurate).

See `metric_calculation_explained.py` for implementation of all three.

---

## Extending to Your Domain

This architecture works for any LLM system. Swap the evaluation metrics:

| Domain | Faithfulness Check | Relevancy Check | Baseline SLO |
|---|---|---|---|
| 🏦 **Banking** | Claims grounded in docs? | Answers the query? | faith > 0.90, relev > 0.88 |
| 🏥 **Healthcare** | Clinical accuracy? | Answers the question? | faith > 0.95, relev > 0.92 |
| ⚖️ **Legal** | Cites valid precedent? | Applies to case? | faith > 0.98, relev > 0.95 |
| 🛒 **E-commerce** | Product info correct? | Addresses customer need? | faith > 0.92, relev > 0.90 |

The four labs stay identical. Only the baseline thresholds and domain-specific checks change.

---

## Why This Matters

**Before observability:** You deploy. Users complain. You blame the model. You have no data.

**After observability:** You see faithfulness drop 0.05 points over 3 days. You roll back. Problem solved. You have receipts.

This is the difference between hope and engineering.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Anthropic Claude Sonnet (primary) · Claude Haiku (scoring) |
| Evaluation | RAGAS metrics · LLM-as-judge · String similarity |
| Vectorization | scikit-learn TF-IDF |
| Monitoring | Custom dashboards · Drift detection · Alert thresholds |
| Data | Pandas · JSON |

---

## Real-World Impact

**Cost savings:** Catch model degradation before it costs you $50k in bad API calls.

**SLA compliance:** Know your quality metrics are meeting SLOs, with proof for auditors.

**Debugging:** When an LLM system breaks, you have traces showing exactly where and why.

---

## Author

**Pramesh Mandraha** — Senior Technology Architect  
15+ years in enterprise modernization for Tier-1 US banks and Fortune 500 clients.  
Specializing in cloud-native architecture, AI systems, and production observability.

[LinkedIn](https://www.linkedin.com/in/pramesh-mandraha-a50b861/) · [GitHub](https://github.com/prameshmandraha)

---

## Next Steps

1. **Run the labs** — `python eval_golden.py` and see your model's quality score
2. **Add your data** — replace golden dataset with your own Q&A pairs
3. **Deploy to production** — use Lab 2 to score every request
4. **Set SLOs** — define acceptable faithfulness/relevancy for your domain
5. **Build alerts** — push drift detection to Slack / PagerDuty

---

*If this is useful, ⭐ star the repo. It helps other AI Architects find it.*

---

## License

MIT — free to use, extend, and adapt.
