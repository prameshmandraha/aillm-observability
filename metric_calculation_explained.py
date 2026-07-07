#!/usr/bin/env python3
"""
Metric Calculation Explained: Three methods for evaluating LLM responses.

This module demonstrates three different approaches to calculate faithfulness,
relevancy, and similarity scores. Choose based on your use case:

1. LLM-as-Judge (current Lab 1 approach) — subjective, expensive, accurate
2. String Similarity (fast, free, deterministic)
3. RAGAS Metrics (rigorous, slower, gold standard for RAG eval)
"""

from anthropic import Anthropic
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import json
import re
from dotenv import load_dotenv
import os

load_dotenv()

# Ensure the ANTHROPIC_API_KEY from the .env is loaded into the environment
if not os.getenv("ANTHROPIC_API_KEY"):
    raise RuntimeError("ANTHROPIC_API_KEY not set in environment. Ensure .env contains ANTHROPIC_API_KEY")


client = Anthropic()


# ============================================================================
# METHOD 1: LLM-as-Judge (Current Lab 1 approach)
# ============================================================================

def score_with_llm_judge(question: str, llm_answer: str, 
                        ideal_answer: str, context: str) -> dict:
    """
    Use Claude Haiku to subjectively score the response.
    
    PROS: 
    - Understands nuance and semantic meaning
    - Catches context-dependent errors
    
    CONS: 
    - Expensive (~$0.001 per evaluation)
    - Slow (100-400ms per response)
    - Subjective, non-deterministic
    
    Metrics:
    - Faithfulness: Is the response grounded in the provided context only?
    - Relevancy: Does it answer the question asked?
    - Similarity: How close is it to the ideal answer?
    """
    prompt = f"""Score this LLM response on three dimensions 0.0 to 1.0. Reply ONLY JSON.

Question: {question}
Context: {context}
LLM Response: {llm_answer}
Ideal Answer: {ideal_answer}

{{
  "faithfulness": <0-1, grounded in context only?>,
  "relevancy": <0-1, answers the question?>,
  "similarity": <0-1, matches ideal answer?>
}}"""

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )
    
    text = response.content[0].text
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"faithfulness": 0.5, "relevancy": 0.5, "similarity": 0.5}
    return {"faithfulness": 0.5, "relevancy": 0.5, "similarity": 0.5}


# ============================================================================
# METHOD 2: String Similarity (Fast, deterministic)
# ============================================================================

def calculate_similarity_tfidf(llm_answer: str, ideal_answer: str) -> float:
    """
    TF-IDF vectorization + cosine similarity.
    
    Fast, deterministic, free. Doesn't understand semantic meaning.
    
    Calculation:
    1. Vectorize both answers using TF-IDF
    2. Compute cosine similarity between vectors
    3. Range: 0.0-1.0 (1.0 = identical, 0.0 = no overlap)
    
    USE CASE: Production online scoring where speed matters.
    """
    vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
    try:
        vectors = vectorizer.fit_transform([llm_answer, ideal_answer])
        similarity = cosine_similarity(vectors[0], vectors[1])[0][0]
        return float(similarity)
    except:
        return 0.5


def calculate_similarity_word_overlap(llm_answer: str, ideal_answer: str) -> float:
    """
    Simple word overlap: What % of words from ideal answer appear in LLM response?
    
    Fastest possible metric. No external dependencies.
    
    Calculation:
    1. Split both into words
    2. Count matching words (set intersection)
    3. Similarity = (matches) / (words in ideal)
    
    Range: 0.0-1.0
    
    USE CASE: Quick sanity checks, very low latency requirements.
    """
    ideal_words = set(ideal_answer.lower().split())
    llm_words = set(llm_answer.lower().split())
    
    if not ideal_words:
        return 1.0
    
    overlap = len(ideal_words & llm_words)
    return overlap / len(ideal_words)


# ============================================================================
# METHOD 3: RAGAS Metrics (Rigorous, gold standard)
# ============================================================================

def calculate_faithfulness_ragas(llm_answer: str, context: str) -> float:
    """
    RAGAS Faithfulness: What % of factual claims in the response 
    are entailed by the context?
    
    Calculation:
    1. Extract factual statements from LLM response
    2. For each statement, check if it's implied by the context
    3. Faithfulness = (verified statements) / (total statements)
    
    Range: 0.0-1.0
    - 1.0 = all claims supported by context
    - 0.5 = half the claims are hallucinated
    - 0.0 = entirely made up
    
    USE CASE: Pre-deployment eval (Lab 1), audit trails, compliance.
    """
    # Step 1: Extract claims
    prompt = f"""Extract all factual claims from this response. Reply ONLY JSON.

Response: {llm_answer}

[{{"claim": "...", "verifiable": true/false}}]"""

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    
    text = response.content[0].text
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if not match:
        return 0.5
    
    try:
        claims = json.loads(match.group(0))
    except json.JSONDecodeError:
        return 0.5
    
    # Step 2: Verify each claim against context
    verified_count = 0
    for claim in claims:
        verify_prompt = f"""Is this claim supported by the context? Reply YES or NO only.

Claim: {claim.get('claim', '')}
Context: {context}"""
        
        verify_response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=10,
            messages=[{"role": "user", "content": verify_prompt}]
        )
        
        if "YES" in verify_response.content[0].text.upper():
            verified_count += 1
    
    # Step 3: Calculate ratio
    if not claims:
        return 1.0  # No claims = perfect faithfulness
    
    return verified_count / len(claims)


def calculate_relevancy_ragas(question: str, llm_answer: str) -> float:
    """
    RAGAS Answer Relevancy: How relevant is the response to the question?
    
    Calculation:
    1. Generate hypothetical questions that could be answered by the response
    2. Check if the original question appears in that set
    3. Relevancy = (overlap) / (hypothetical questions)
    
    Range: 0.0-1.0
    - 1.0 = response directly answers the question
    - 0.5 = response partially answers the question
    - 0.0 = response ignores the question entirely
    
    USE CASE: Pre-deployment eval, measure answer-to-question match.
    """
    # Step 1: Generate hypothetical questions
    prompt = f"""Generate 3 questions that this response could answer. Reply ONLY JSON.

Response: {llm_answer}

[{{"question": "..."}}]"""

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )
    
    text = response.content[0].text
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if not match:
        return 0.5
    
    try:
        hypothetical_qs = json.loads(match.group(0))
    except json.JSONDecodeError:
        return 0.5
    
    # Step 2: Check if original question matches any hypothetical
    check_prompt = f"""Is the original question similar to any of these hypothetical ones? Reply YES or NO.

Original: {question}
Hypothetical: {json.dumps([q.get('question', '') for q in hypothetical_qs])}"""
    
    check_response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=10,
        messages=[{"role": "user", "content": check_prompt}]
    )
    
    return 1.0 if "YES" in check_response.content[0].text.upper() else 0.3


# ============================================================================
# COMPARISON: Side-by-side all three methods
# ============================================================================

def compare_all_methods(question: str, llm_answer: str, 
                       ideal_answer: str, context: str) -> dict:
    """
    Compare all three scoring methods on the same response.
    Shows trade-offs between cost, speed, and accuracy.
    """
    print(f"\n{'='*70}")
    print(f"COMPARING METRIC CALCULATION METHODS")
    print(f"{'='*70}")
    print(f"\nQuestion: {question}")
    print(f"\nLLM Answer: {llm_answer[:100]}...")
    print(f"\nIdeal Answer: {ideal_answer[:100]}...")
    print(f"\nContext: {context[:100]}...")
    
    # Method 1: LLM Judge
    print(f"\n{'-'*70}")
    print(f"1️⃣  METHOD 1: LLM-as-Judge (Claude Haiku subjectively scores)")
    print(f"{'-'*70}")
    print("Speed: Slow (100-400ms)")
    print("Cost: Expensive (~$0.001 per eval)")
    print("Accuracy: High (understands nuance)")
    print("Deterministic: No (different runs may vary)")
    
    llm_scores = score_with_llm_judge(question, llm_answer, ideal_answer, context)
    print(f"\nResults:")
    print(f"  Faithfulness: {llm_scores.get('faithfulness', 0):.3f}")
    print(f"  Relevancy:    {llm_scores.get('relevancy', 0):.3f}")
    print(f"  Similarity:   {llm_scores.get('similarity', 0):.3f}")
    
    # Method 2: String Similarity
    print(f"\n{'-'*70}")
    print(f"2️⃣  METHOD 2: String Similarity (TF-IDF vectorization)")
    print(f"{'-'*70}")
    print("Speed: Fast (<1ms)")
    print("Cost: Free")
    print("Accuracy: Medium (doesn't understand meaning)")
    print("Deterministic: Yes (same input = same output)")
    
    string_sim = calculate_similarity_tfidf(llm_answer, ideal_answer)
    word_overlap = calculate_similarity_word_overlap(llm_answer, ideal_answer)
    print(f"\nResults:")
    print(f"  TF-IDF Similarity: {string_sim:.3f}")
    print(f"  Word Overlap:      {word_overlap:.3f}")
    
    # Method 3: RAGAS
    print(f"\n{'-'*70}")
    print(f"3️⃣  METHOD 3: RAGAS Metrics (Gold standard for RAG eval)")
    print(f"{'-'*70}")
    print("Speed: Slow (requires multiple LLM calls)")
    print("Cost: Moderate-to-Expensive")
    print("Accuracy: Very High (rigorous claim verification)")
    print("Deterministic: No (uses LLM scoring)")
    
    ragas_faith = calculate_faithfulness_ragas(llm_answer, context)
    ragas_relev = calculate_relevancy_ragas(question, llm_answer)
    print(f"\nResults:")
    print(f"  Faithfulness: {ragas_faith:.3f}")
    print(f"  Relevancy:    {ragas_relev:.3f}")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"WHICH METHOD TO USE?")
    print(f"{'='*70}")
    print(f"""
Pre-deployment (Lab 1 - offline eval):
  → Use LLM-as-judge OR RAGAS (spend the tokens for accuracy)
  → Validation on a golden dataset — quality over speed
  
Production (Lab 2 - online scoring):
  → Use string similarity (TF-IDF) for speed
  → Sample every 100th request with LLM-judge for audit trail
  → Accept latency trade-off: TF-IDF <1ms vs LLM 200-400ms
  
Drift detection (Lab 3):
  → Use fast metrics (string similarity, word overlap)
  → Alert on statistical changes in the metric, not absolute scores
  → Trending matters more than individual accuracy
  
Production at scale (10k+ requests/day):
  → String similarity for all requests
  → LLM-as-judge on a random 1% sample (audit + accuracy check)
  → RAGAS only for regression testing before model updates
    """)
    
    return {
        "llm_judge": llm_scores,
        "tfidf_similarity": string_sim,
        "word_overlap": word_overlap,
        "ragas_faithfulness": ragas_faith,
        "ragas_relevancy": ragas_relev,
    }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Real example from banking domain
    question = "What is the wire transfer limit for corporate accounts?"
    llm_answer = "The corporate wire transfer limit is $500,000 per day for standard processing and $1,000,000 per day for expedited requests."
    ideal_answer = "The corporate wire transfer limit is $500,000 per day."
    context = "Corporate wire transfer limit is $500,000 per day. Standard processing is 1-2 business days. Expedited requests available for additional fee."
    
    results = compare_all_methods(question, llm_answer, ideal_answer, context)
    
    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    print(f"{'Metric':<25} {'LLM Judge':<15} {'TF-IDF':<15} {'Word Overlap':<15} {'RAGAS':<15}")
    print(f"{'-'*85}")
    print(f"{'Faithfulness':<25} {results['llm_judge'].get('faithfulness', 0):<15.3f} {'N/A':<15} {'N/A':<15} {results['ragas_faithfulness']:<15.3f}")
    print(f"{'Relevancy':<25} {results['llm_judge'].get('relevancy', 0):<15.3f} {'N/A':<15} {'N/A':<15} {results['ragas_relevancy']:<15.3f}")
    print(f"{'Similarity':<25} {results['llm_judge'].get('similarity', 0):<15.3f} {results['tfidf_similarity']:<15.3f} {results['word_overlap']:<15.3f} {'N/A':<15}")
    print(f"{'Speed':<25} {'Slow (200ms)':<15} {'<1ms':<15} {'<1ms':<15} {'Slow (>1s)':<15}")
    print(f"{'Cost':<25} {'~$0.001':<15} {'Free':<15} {'Free':<15} {'~$0.005':<15}")
