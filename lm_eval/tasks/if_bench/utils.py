"""Utilities for the AllenAI IF (Instruction Following) benchmark task.

Uses checkers.py to extract constraints from prompts and verify responses.
"""

from typing import Dict, List

from lm_eval.tasks.if_bench.checkers import (
    compute_scores,
    extract_constraints,
)


def doc_to_text(doc: dict) -> str:
    """Extract the user prompt from the messages field."""
    return doc["messages"][0]["content"]


def process_results(doc: dict, results: List[str]) -> Dict:
    """Score the model response against IF constraints in the prompt."""
    prompt = doc["messages"][0]["content"]
    response = results[0]

    scores = compute_scores(prompt, response)

    # constraint_coverage: fraction of prompts where we detect >= 1 constraint
    has_constraints = 1 if scores["num_constraints"] > 0 else 0

    return {
        "prompt_level_acc": scores["prompt_level_acc"],
        "inst_level_acc": scores["inst_level_acc"],
        "constraint_coverage": has_constraints,
    }


def agg_inst_level_acc(items):
    """Aggregate instruction-level accuracy across all constraints."""
    flat = [item for sublist in items for item in sublist]
    if not flat:
        return 0.0
    return sum(flat) / len(flat)
