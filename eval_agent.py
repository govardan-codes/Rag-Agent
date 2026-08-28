"""
Minimal LangSmith evaluation harness.

Usage:
    1. Ingest a few documents first via POST /upload (or call
       app.rag_pipeline.ingest_document directly).
    2. Fill in EVAL_CASES below with real question/expected-answer pairs
       for whatever documents you actually indexed.
    3. Run: python eval_agent.py
    4. View traces + eval results at https://smith.langchain.com under
       the project name set in LANGCHAIN_PROJECT.

This intentionally keeps the eval logic simple (LLM-graded correctness)
so it's easy to explain and extend -- e.g. swap in exact-match, ROUGE,
or a custom rubric per question type.
"""

from __future__ import annotations

from langsmith import Client
from langsmith.evaluation import evaluate
from langchain_openai import ChatOpenAI

from app.agent import ask_agent
from app.config import LANGCHAIN_PROJECT

# Fill these in with real Q/A pairs grounded in documents you've ingested.
EVAL_CASES = [
    {
        "inputs": {"question": "What is this document about?"},
        "outputs": {"expected": "A grounded, on-topic summary citing the source file."},
    },
]

_judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def target(inputs: dict) -> dict:
    result = ask_agent(inputs["question"])
    return {"answer": result["answer"]}


def correctness_evaluator(run, example) -> dict:
    """LLM-as-judge: does the answer plausibly satisfy the expectation?"""
    question = example.inputs["question"]
    expected = example.outputs["expected"]
    actual = run.outputs.get("answer", "")

    judgement = _judge_llm.invoke(
        f"Question: {question}\n"
        f"Expected criteria: {expected}\n"
        f"Actual answer: {actual}\n\n"
        "Does the actual answer satisfy the expected criteria and stay "
        "grounded in retrieved document content (not fabricated)? "
        "Reply with only YES or NO."
    )
    score = 1 if "YES" in judgement.content.upper() else 0
    return {"key": "grounded_correctness", "score": score}


def main():
    client = Client()
    dataset_name = f"{LANGCHAIN_PROJECT}-eval"

    if not client.has_dataset(dataset_name=dataset_name):
        dataset = client.create_dataset(dataset_name=dataset_name)
        for case in EVAL_CASES:
            client.create_example(
                inputs=case["inputs"],
                outputs=case["outputs"],
                dataset_id=dataset.id,
            )

    evaluate(
        target,
        data=dataset_name,
        evaluators=[correctness_evaluator],
        experiment_prefix="rag-agent-eval",
    )


if __name__ == "__main__":
    main()
