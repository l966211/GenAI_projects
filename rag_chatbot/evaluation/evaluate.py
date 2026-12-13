"""
Phase 5 — GenAI Performance Evaluation using RAGAS

Metrics evaluated:
  - faithfulness:        Does the answer only use facts from the context? (hallucination check)
  - answer_relevancy:    Is the answer relevant to the question?
  - context_precision:   Are the retrieved chunks actually needed to answer?
  - context_recall:      Does the retrieved context cover what's needed? (needs ground truth)

Usage:
    python evaluation/evaluate.py
    python evaluation/evaluate.py --questions evaluation/test_questions.json
"""

import json
import logging
import os
from pathlib import Path

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from app.llm_engine import answer_query
from app.memory import create_memory

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Test questions — these cover all 7 industries from the assignment
# ---------------------------------------------------------------------------

DEFAULT_TEST_QUESTIONS = [
    {
        "question": "How is generative AI being used in the energy sector?",
        "ground_truth": "GenAI is used in the energy sector for predictive maintenance, grid modernisation, optimising renewable energy output, and automating routine operational workflows.",
        "industry": "ER&I",
    },
    {
        "question": "What are the main risks of using generative AI in financial services?",
        "ground_truth": "Key risks include hallucinations in financial advice, regulatory compliance challenges, data privacy concerns, model bias, and operational risk from automation failures.",
        "industry": "Financial",
    },
    {
        "question": "How is generative AI transforming retail and consumer markets?",
        "ground_truth": "GenAI is being used for personalised product recommendations, AI-powered customer service chatbots, dynamic pricing, inventory forecasting, and virtual try-on experiences.",
        "industry": "Consumer",
    },
    {
        "question": "What are the key use cases for generative AI in healthcare?",
        "ground_truth": "Healthcare use cases include clinical documentation automation, drug discovery acceleration, medical image analysis, patient triage chatbots, and personalised treatment planning.",
        "industry": "LSHC",
    },
    {
        "question": "How are telecom companies using generative AI?",
        "ground_truth": "Telecom companies use GenAI for network optimisation, automated customer support, churn prediction, fraud detection, and generating personalised service offers.",
        "industry": "TMT",
    },
    {
        "question": "What are the challenges of deploying generative AI in government?",
        "ground_truth": "Challenges include data privacy regulations, lack of AI governance frameworks, public trust concerns, legacy system integration, and the need for explainability.",
        "industry": "Government",
    },
    {
        "question": "What hallucination management strategies are used in RAG systems?",
        "ground_truth": "Strategies include strict retrieval-grounded prompts, confidence thresholding, source citation requirements, low temperature settings, and human-in-the-loop validation.",
        "industry": "All",
    },
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_evaluation(test_questions: list[dict], output_path: str = "evaluation/results.csv") -> pd.DataFrame:
    """
    Run each test question through the RAG pipeline, collect outputs,
    then evaluate with RAGAS.
    """
    questions, answers, contexts, ground_truths = [], [], [], []

    for item in test_questions:
        log.info("Evaluating: %s", item["question"][:60])
        memory = create_memory()

        result = answer_query(
            query=item["question"],
            memory=memory,
            industry_filter=item.get("industry") if item.get("industry") != "All" else None,
        )

        questions.append(item["question"])
        answers.append(result["answer"])
        ground_truths.append(item.get("ground_truth", ""))
        contexts.append([chunk["content"] for chunk in result["retrieved_chunks"]])

    # Build RAGAS dataset
    dataset = Dataset.from_dict({
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts,
        "ground_truth": ground_truths,
    })

    log.info("Running RAGAS evaluation …")
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    df = result.to_pandas()
    df["question"] = questions

    # Reorder columns for clarity
    cols = ["question", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    df = df[[c for c in cols if c in df.columns]]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)
    print(df.to_string(index=False))
    print("\nMean scores:")
    numeric_cols = df.select_dtypes("number").columns
    print(df[numeric_cols].mean().to_string())
    print("=" * 60)
    print(f"\nFull results saved to: {output_path}")

    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--questions",
        default=None,
        help="Path to JSON file with test questions (optional — uses defaults if omitted)",
    )
    ap.add_argument("--output", default="evaluation/results.csv")
    args = ap.parse_args()

    if args.questions:
        with open(args.questions) as f:
            questions = json.load(f)
    else:
        questions = DEFAULT_TEST_QUESTIONS

    run_evaluation(questions, args.output)
