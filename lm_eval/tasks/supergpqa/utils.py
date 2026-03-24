"""Utility functions for SuperGPQA benchmark."""

from typing import Dict, List


LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]


def doc_to_text(doc: dict) -> str:
    """Format a SuperGPQA question with its variable-length options."""
    options = doc["options"]
    question = doc["question"]

    choices_str = "\n".join(
        f"({LABELS[i]}) {opt}" for i, opt in enumerate(options)
    )

    return (
        f"The following is a multiple choice question about {doc['subfield'].lower()}. "
        f'Think step by step and then finish your answer with "the answer is (X)" '
        f"where X is the correct letter choice.\n\n"
        f"Question: {question}\n"
        f"Choices:\n{choices_str}\n"
        f"Answer:"
    )


def fewshot_to_text(doc: dict) -> str:
    """Format a few-shot example with the answer included."""
    text = doc_to_text(doc)
    answer_letter = doc["answer_letter"]
    return f"{text} The answer is ({answer_letter})."
