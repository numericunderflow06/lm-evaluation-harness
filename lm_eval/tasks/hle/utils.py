"""Utility functions for Humanity's Last Exam (HLE) benchmark.

Filters out image-based questions and handles both short-answer and
multiple-choice question types.
"""

from typing import Dict, List

from datasets import Dataset


LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]


def filter_text_only(dataset: Dataset) -> Dataset:
    """Filter out questions that require images."""
    return dataset.filter(
        lambda x: x["image"] is None or x["image"] == ""
    )


def doc_to_text(doc: dict) -> str:
    """Format an HLE question based on its answer type."""
    question = doc["question"]
    answer_type = doc.get("answer_type", "short-answer")

    if "multiple" in answer_type.lower() or "choice" in answer_type.lower():
        return (
            f"Answer the following multiple choice question. "
            f'Give your final answer as "the answer is (X)" where X is the correct letter.\n\n'
            f"Question: {question}\n"
            f"Answer:"
        )
    else:
        return (
            f"Answer the following question concisely with just the answer, no explanation.\n\n"
            f"Question: {question}\n"
            f"Answer:"
        )


def process_results(doc: dict, results: List[str]) -> Dict[str, int]:
    """Check if model response matches the target answer."""
    response = results[0].strip()
    target = str(doc["answer"]).strip()

    # For multiple choice, extract the letter
    answer_type = doc.get("answer_type", "short-answer")
    if "multiple" in answer_type.lower() or "choice" in answer_type.lower():
        # Try to extract letter from response
        import re
        patterns = [
            r'[Tt]he answer is\s+\(?([A-J])\)?',
            r'\(([A-J])\)',
            r'^([A-J])$',
        ]
        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                response = match.group(1)
                break

        if response.upper() == target.upper():
            return {"exact_match": 1}
        return {"exact_match": 0}

    # For short-answer, do case-insensitive comparison
    if response.lower() == target.lower():
        return {"exact_match": 1}

    # Check if target is contained in response (for verbose answers)
    if target.lower() in response.lower():
        return {"exact_match": 1}

    return {"exact_match": 0}
