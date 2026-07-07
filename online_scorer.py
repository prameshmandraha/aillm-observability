# online_scorer.py
import re

from anthropic import Anthropic
from dataclasses import dataclass, asdict
import json, time, statistics
from collections import deque
from dotenv import load_dotenv
import os

load_dotenv()

# Ensure the ANTHROPIC_API_KEY from the .env is loaded into the environment
if not os.getenv("ANTHROPIC_API_KEY"):
    raise RuntimeError("ANTHROPIC_API_KEY not set in environment. Ensure .env contains ANTHROPIC_API_KEY")



client = Anthropic()

@dataclass
class RequestScore:
    request_id: str
    timestamp: float
    question: str
    answer: str
    faithfulness: float
    relevancy: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float

# Token pricing (approximate — update from Anthropic pricing page)
PRICING = {
    "claude-sonnet-4-6": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "claude-haiku-4-5-20251001": {"input": 0.25 / 1_000_000, "output": 1.25 / 1_000_000},
}

def extract_json_from_response(text: str) -> dict:
    """Extract JSON from response, handling markdown fences and extra text."""
    # Remove markdown code fences
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    
    # Find JSON object
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    
    # Fallback
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return {}

def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    p = PRICING.get(model, PRICING["claude-sonnet-4-6"])
    return round(input_tokens * p["input"] + output_tokens * p["output"], 6)

def score_live_response(question: str, answer: str, context: str) -> tuple[float, float]:
    """Lightweight online scoring — two metrics only to keep latency low."""
    print("Here context is "+f"{context}:")
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=100,
            messages=[{"role": "user", "content": f"""Score this response. JSON only.
Question: {question}
Context: {context}
Answer: {answer}
{{"faithfulness": <0-1>, "relevancy": <0-1>}}"""}]
        )
        # response.content may be a list of parts depending on SDK; handle safely
        raw_text = ""
        if hasattr(response, "content"):
            try:
                raw_text = response.content[0].text.strip()
            except Exception:
                raw_text = str(response.content)
        else:
            raw_text = str(response)

        scores = extract_json_from_response(raw_text)
        return (
            float(scores.get("faithfulness", 0.5)),
            float(scores.get("relevancy", 0.5)),
        )
    except Exception as e:
        print(f"    ⚠️  Scoring error: {e}. Using default scores (0.5)")
        return 0.5, 0.5


class OnlineScorer:
    def __init__(self, window_size: int = 100):
        self.scores: deque = deque(maxlen=window_size)  # rolling window
        self.model = "claude-sonnet-4-6"

    def handle_request(self, request_id: str, question: str, context: str) -> RequestScore:
        start = time.time()

        # Primary LLM call
        result = client.messages.create(
            model=self.model,
            max_tokens=512,
            system="Answer using provided context only.",
            messages=[{"role": "user", "content":
                f"Context: {context}\n\nQuestion: {question}"}]
        )
        latency = (time.time() - start) * 1000
        answer = result.content[0].text

        # Async score (in prod: push to a queue, score out-of-band)
        faith, relev = score_live_response(question, answer, context)
        cost = compute_cost(self.model, result.usage.input_tokens, result.usage.output_tokens)

        score = RequestScore(
            request_id=request_id,
            timestamp=time.time(),
            question=question,
            answer=answer,
            faithfulness=faith,
            relevancy=relev,
            latency_ms=round(latency, 1),
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            cost_usd=cost
        )
        self.scores.append(score)
        return score

    def get_live_metrics(self) -> dict:
        if not self.scores:
            return {}
        window = list(self.scores)
        return {
            "requests_in_window": len(window),
            "avg_faithfulness":   round(statistics.mean(s.faithfulness for s in window), 3),
            "avg_relevancy":      round(statistics.mean(s.relevancy for s in window), 3),
            "avg_latency_ms":     round(statistics.mean(s.latency_ms for s in window), 1),
            "p95_latency_ms":     round(sorted(s.latency_ms for s in window)[int(len(window)*0.95)], 1),
            "total_cost_usd":     round(sum(s.cost_usd for s in window), 4),
            "cost_per_query_usd": round(statistics.mean(s.cost_usd for s in window), 6),
        }

# Simulate live traffic
scorer = OnlineScorer()
test_requests = [
    ("req-001", "What is RAG?",
     "RAG stands for Retrieval-Augmented Generation. It combines retrieval of relevant documents with LLM generation."),
    ("req-002", "How does prompt injection work?",
     "Prompt injection is an attack where malicious instructions are embedded in user input to override system prompts."),
    ("req-003", "What is model drift?",
     "Model drift occurs when LLM output quality degrades over time due to changes in input distribution or model updates."),
]

print("Simulating live requests...\n")
for req_id, question, context in test_requests:
    score = scorer.handle_request(req_id, question, context)
    print(f"{req_id}: faith={score.faithfulness:.2f} relev={score.relevancy:.2f} "
          f"latency={score.latency_ms:.0f}ms cost=${score.cost_usd:.5f}")

print("\nLive metrics window:")
for k, v in scorer.get_live_metrics().items():
    print(f"  {k}: {v}")