"""Utility functions for SimpleQA factuality benchmark."""

from typing import Dict, List


def process_results(doc: dict, results: List[str]) -> Dict[str, int]:
    """Check if the model's response contains the correct answer."""
    response = results[0].strip().lower()
    target = doc["answer"].strip().lower()

    # Check for exact containment of the target in the response
    if target in response:
        return {"exact_match": 1}

    return {"exact_match": 0}
