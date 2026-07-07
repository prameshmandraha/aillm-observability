# eval_golden.py
from anthropic import Anthropic
from dataclasses import dataclass
import json, statistics
import time
import re
from dotenv import load_dotenv
import os

load_dotenv()

# Ensure the ANTHROPIC_API_KEY from the .env is loaded into the environment
if not os.getenv("ANTHROPIC_API_KEY"):
    raise RuntimeError("ANTHROPIC_API_KEY not set in environment. Ensure .env contains ANTHROPIC_API_KEY")


client = Anthropic()

GOLDEN_DATASET = [
    {
        "id": "q001",
        "question": "What is the capital of France?",
        "ideal_answer": "Paris",
        "context": "France is a country in Western Europe. Its capital city is Paris.",
        "category": "factual"
    },
    {
        "id": "q002",
        "question": "What are the main benefits of microservices architecture?",
        "ideal_answer": "Independent deployment, scalability per service, technology flexibility, fault isolation",
        "context": "Microservices architecture decomposes applications into small independent services that can be deployed, scaled, and updated independently.",
        "category": "technical"
    },
    {
        "id": "q003",
        "question": "Summarise the key risk of using LLMs in production",
        "ideal_answer": "Hallucination, prompt injection, data privacy exposure, non-determinism, cost unpredictability",
        "context": "LLMs in production face risks including hallucination of facts, prompt injection attacks, PII exposure in training or inference, non-deterministic outputs, and unpredictable token costs.",
        "category": "analysis"
    },
]
 
 
@dataclass
class EvalResult:
    question_id: str
    question: str
    llm_answer: str
    ideal_answer: str
    faithfulness_score: float
    relevancy_score: float
    similarity_score: float
    latency_ms: float
 
 
def extract_json_from_response(text: str) -> dict:
    """Extract JSON from response, handling markdown code fences."""
    # Remove markdown code fences
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    
    # Try to find JSON object
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        json_str = match.group(0)
        return json.loads(json_str)
    
    # Fallback: try entire text
    return json.loads(text.strip())
 
 
def score_response(question: str, llm_answer: str,
                   ideal_answer: str, context: str) -> tuple:
    """Score LLM response using Claude Haiku as judge."""
    judge_prompt = f"""Score this LLM response on three dimensions 0.0 to 1.0. Reply ONLY with JSON.
 
Question: {question}
Context: {context}
LLM Answer: {llm_answer}
Ideal Answer: {ideal_answer}
 
{{
  "faithfulness": <0.0-1.0>,
  "relevancy": <0.0-1.0>,
  "similarity": <0.0-1.0>
}}"""
 
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            messages=[{"role": "user", "content": judge_prompt}]
        )
        
        response_text = response.content[0].text
        scores = extract_json_from_response(response_text)
        
        return (
            float(scores.get("faithfulness", 0.5)),
            float(scores.get("relevancy", 0.5)),
            float(scores.get("similarity", 0.5))
        )
    except Exception as e:
        print(f"    ⚠️  Scoring error: {e}. Using default scores (0.5)")
        return 0.5, 0.5, 0.5
 
 
def run_evaluation(dataset: list, model: str = "claude-sonnet-4-6") -> list:
    """Run evaluation on golden dataset."""
    results = []
    
    for item in dataset:
        start = time.time()
        
        # Get LLM answer
        response = client.messages.create(
            model=model,
            max_tokens=512,
            system="Answer using only the provided context. Be concise.",
            messages=[{
                "role": "user",
                "content": f"Context: {item['context']}\n\nQuestion: {item['question']}"
            }]
        )
        
        latency = (time.time() - start) * 1000
        llm_answer = response.content[0].text
        print("llm response from model: " + llm_answer)
        
        # Score the response
        faith, relev, simil = score_response(
            item["question"], 
            llm_answer,
            item["ideal_answer"], 
            item["context"]
        )
        
        result = EvalResult(
            question_id=item["id"],
            question=item["question"],
            llm_answer=llm_answer,
            ideal_answer=item["ideal_answer"],
            faithfulness_score=faith,
            relevancy_score=relev,
            similarity_score=simil,
            latency_ms=round(latency, 1)
        )
        results.append(result)
        print(f"  {item['id']}: faith={faith:.2f} relev={relev:.2f} sim={simil:.2f} ({latency:.0f}ms)")
    
    return results
 
 
def print_summary(results: list):
    """Print evaluation summary."""
    print("\n=== Evaluation Summary ===")
    print(f"Questions evaluated : {len(results)}")
    print(f"Avg faithfulness   : {statistics.mean(r.faithfulness_score for r in results):.3f}")
    print(f"Avg relevancy      : {statistics.mean(r.relevancy_score for r in results):.3f}")
    print(f"Avg similarity     : {statistics.mean(r.similarity_score for r in results):.3f}")
    print(f"Avg latency        : {statistics.mean(r.latency_ms for r in results):.0f}ms")
    
    flagged = [r for r in results if r.faithfulness_score < 0.7]
    if flagged:
        print(f"\n⚠️  {len(flagged)} response(s) with low faithfulness:")
        for r in flagged:
            print(f"   {r.question_id}: {r.question[:60]}...")
 
 
if __name__ == "__main__":
    print("Running evaluation on golden dataset...\n")
    results = run_evaluation(GOLDEN_DATASET)
    print_summary(results)