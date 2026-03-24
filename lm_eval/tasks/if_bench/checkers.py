"""Instruction-following constraint checkers for AllenAI IF_sft_data_verified.

Each checker:
  1. Has an `extract(prompt) -> list[dict]` that parses constraint parameters
     from the user prompt text via regex.
  2. Has a `check(response, params) -> bool` that verifies the response.

The main entry point is `extract_and_check_all(prompt, response)` which
returns per-constraint results.
"""

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ConstraintResult:
    constraint_type: str
    description: str
    satisfied: bool
    params: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Individual constraint checkers
# ---------------------------------------------------------------------------

def _check_all_caps(response: str, params: dict) -> bool:
    """Response should be entirely in capital letters."""
    # Only check alphabetic characters
    alpha = "".join(c for c in response if c.isalpha())
    return alpha == alpha.upper() and len(alpha) > 0


def _check_all_lowercase(response: str, params: dict) -> bool:
    """Response should be entirely in lowercase letters."""
    alpha = "".join(c for c in response if c.isalpha())
    return alpha == alpha.lower() and len(alpha) > 0


def _check_capital_word_frequency(response: str, params: dict) -> bool:
    """Count of all-caps words must satisfy the constraint."""
    op = params["op"]
    target = params["count"]
    words = re.findall(r"\b[A-Z]{2,}\b", response)
    return _compare(len(words), op, target)


def _check_forbidden_char(response: str, params: dict) -> bool:
    """Response should not contain a specific character."""
    char = params["char"]
    return char not in response


def _check_include_keywords(response: str, params: dict) -> bool:
    """Response must include all specified keywords."""
    keywords = params["keywords"]
    resp_lower = response.lower()
    return all(kw.lower() in resp_lower for kw in keywords)


def _check_exclude_keywords(response: str, params: dict) -> bool:
    """Response must NOT include any of the specified keywords."""
    keywords = params["keywords"]
    resp_lower = response.lower()
    return all(kw.lower() not in resp_lower for kw in keywords)


def _check_word_frequency(response: str, params: dict) -> bool:
    """A specific word must appear at least N times."""
    word = params["word"].lower()
    min_count = params["min_count"]
    words = response.lower().split()
    count = sum(1 for w in words if w.strip(".,!?;:\"'()[]{}") == word)
    return count >= min_count


def _check_letter_frequency(response: str, params: dict) -> bool:
    """A specific letter should appear at least N times."""
    letter = params["letter"].lower()
    min_count = params["min_count"]
    count = response.lower().count(letter)
    return count >= min_count


def _check_bullet_points(response: str, params: dict) -> bool:
    """Response must contain exactly N bullet points."""
    target = params["count"]
    # Count markdown bullet points (*, -, •) at start of lines
    bullets = re.findall(r"^\s*[\*\-•]\s", response, re.MULTILINE)
    # Also count numbered lists
    numbered = re.findall(r"^\s*\d+[\.\)]\s", response, re.MULTILINE)
    total = len(bullets) + len(numbered)
    return total == target


def _check_sentence_count(response: str, params: dict) -> bool:
    """Response must contain a certain number of sentences."""
    op = params["op"]  # "exactly", "at_least", "at_most", "less_than"
    target = params["count"]
    # Split on sentence-ending punctuation
    sentences = re.split(r"[.!?]+", response.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    count = len(sentences)
    return _compare(count, op, target)


def _check_paragraph_count(response: str, params: dict) -> bool:
    """Response must contain a certain number of paragraphs."""
    op = params["op"]
    target = params["count"]
    paragraphs = [p.strip() for p in response.split("\n\n") if p.strip()]
    count = len(paragraphs)
    return _compare(count, op, target)


def _check_word_count(response: str, params: dict) -> bool:
    """Response must have a certain word count."""
    op = params["op"]
    target = params["count"]
    words = response.split()
    count = len(words)
    return _compare(count, op, target)


def _check_placeholders(response: str, params: dict) -> bool:
    """Response must contain at least N placeholders in [square brackets]."""
    min_count = params["min_count"]
    placeholders = re.findall(r"\[[^\[\]]+\]", response)
    return len(placeholders) >= min_count


def _check_json_format(response: str, params: dict) -> bool:
    """Response must be valid JSON."""
    # Try to find JSON in the response
    try:
        json.loads(response.strip())
        return True
    except json.JSONDecodeError:
        pass
    # Try to extract JSON from markdown code blocks
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", response)
    if match:
        try:
            json.loads(match.group(1).strip())
            return True
        except json.JSONDecodeError:
            pass
    return False


def _check_language(response: str, params: dict) -> bool:
    """Response should be in a specific language. Best-effort check."""
    lang = params["language"].lower()
    if lang == "english":
        # Check if most words are ASCII
        words = response.split()
        if not words:
            return False
        ascii_words = sum(1 for w in words if all(ord(c) < 128 for c in w))
        return ascii_words / len(words) > 0.8
    # For other languages, we do a basic check - not perfect
    return True


def _check_end_with(response: str, params: dict) -> bool:
    """Response must end with a specific string."""
    target = params["target"].strip()
    return response.strip().endswith(target)


def _check_start_with(response: str, params: dict) -> bool:
    """Response must start with a specific string."""
    target = params["target"].strip()
    return response.strip().startswith(target)


def _check_no_commas(response: str, params: dict) -> bool:
    """Response should not contain commas."""
    return "," not in response


def _check_postscript(response: str, params: dict) -> bool:
    """Response should contain a postscript (P.S., P.P.S., or similar)."""
    return bool(re.search(
        r"P\.?\s*S\.?|P\.?\s*P\.?\s*S\.?|[Pp]ostscript|post-script",
        response,
    ))


def _check_sections(response: str, params: dict) -> bool:
    """Response should contain sections with headers."""
    min_count = params.get("min_count", 2)
    # Look for markdown headers or SECTION markers
    headers = re.findall(r"^#+\s", response, re.MULTILINE)
    section_markers = re.findall(
        r"^(?:SECTION|Section)\s*\d*\s*:", response, re.MULTILINE
    )
    return len(headers) + len(section_markers) >= min_count


def _check_highlighted(response: str, params: dict) -> bool:
    """Response should contain highlighted sections (markdown bold/italic)."""
    min_count = params.get("min_count", 1)
    highlights = re.findall(r"\*[^*]+\*", response)
    return len(highlights) >= min_count


def _check_title(response: str, params: dict) -> bool:
    """Response should contain a title (wrapped in <<>>)."""
    return bool(re.search(r"<<[^>]+>>", response))


# ---------------------------------------------------------------------------
# Comparison helper
# ---------------------------------------------------------------------------

def _compare(count: int, op: str, target: int) -> bool:
    if op == "exactly":
        return count == target
    elif op == "at_least":
        return count >= target
    elif op == "at_most" or op == "no_more_than":
        return count <= target
    elif op == "less_than":
        return count < target
    elif op == "more_than":
        return count > target
    return False


# ---------------------------------------------------------------------------
# Constraint extraction from prompt text
# ---------------------------------------------------------------------------

def extract_constraints(prompt: str) -> List[dict]:
    """Parse constraint specifications from the user prompt text.

    Returns a list of dicts, each with 'type', 'params', and 'description'.
    """
    constraints = []
    text = prompt

    # --- Capital word frequency ("words with all capital letters should appear at least/less than N") ---
    for m in re.finditer(
        r"words with all capital letters should appear\s+(at least|less than|at most|more than|exactly)\s+(\d+)\s+times?",
        text, re.IGNORECASE,
    ):
        op_map = {
            "at least": "at_least", "less than": "less_than",
            "at most": "at_most", "more than": "more_than", "exactly": "exactly",
        }
        constraints.append({
            "type": "capital_word_frequency",
            "params": {"op": op_map.get(m.group(1).lower(), "at_least"), "count": int(m.group(2))},
            "description": f"All-caps words should appear {m.group(1)} {m.group(2)} times",
        })

    # --- All capital letters (entire response) ---
    # Must NOT match "words with all capital letters should appear"
    if re.search(
        r"(?:(?:your (?:entire )?response|answer|reply).*(?:in all capital letters|all uppercase|ALL CAPS|entirely in uppercase)|"
        r"(?:in all capital letters|entirely in uppercase).*(?:your|response|answer))",
        text, re.IGNORECASE,
    ) and not re.search(r"words with all capital letters should appear", text, re.IGNORECASE):
        constraints.append({
            "type": "all_caps",
            "params": {},
            "description": "Response should be in all capital letters",
        })

    # --- All lowercase ---
    if re.search(
        r"(?:(?:your (?:entire )?response|answer|reply).*(?:all lowercase|in lowercase|lowercase letters)|"
        r"(?:all lowercase|no capital letters).*(?:allowed|your|response))",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "all_lowercase",
            "params": {},
            "description": "Response should be in all lowercase",
        })

    # --- Forbidden characters ---
    for m in re.finditer(
        r"refrain from the use of\s+(?:any\s+)?([^(]+?)(?:\s*\(i\.e\.\s*([^)]+)\))?(?:\s+as punctuation|\s+in)",
        text, re.IGNORECASE,
    ):
        char_desc = m.group(2) if m.group(2) else m.group(1).strip()
        char_map = {
            "exclamation marks": "!",
            "exclamation mark": "!",
            "commas": ",",
            "comma": ",",
            "dots": ".",
            "periods": ".",
            "period": ".",
            "semicolons": ";",
            "semicolon": ";",
            "colons": ":",
            "colon": ":",
            "question marks": "?",
            "question mark": "?",
        }
        char = None
        for desc, c in char_map.items():
            if desc in char_desc.lower():
                char = c
                break
        if char is None:
            # Try single char match
            raw = m.group(1).strip()
            if len(raw) == 1:
                char = raw
        if char:
            constraints.append({
                "type": "forbidden_char",
                "params": {"char": char},
                "description": f"Response must not contain '{char}'",
            })

    # --- No commas (separate pattern) ---
    if re.search(r"refrain from.*any commas", text, re.IGNORECASE) and not any(
        c["type"] == "forbidden_char" and c["params"].get("char") == ","
        for c in constraints
    ):
        constraints.append({
            "type": "no_commas",
            "params": {},
            "description": "Response must not contain commas",
        })

    # --- Include keywords ---
    for m in re.finditer(
        r"(?<!not )(?<!do not )(?<!don't )include keywords?\s*\[([^\]]+)\]",
        text, re.IGNORECASE,
    ):
        raw = m.group(1)
        keywords = [k.strip().strip("'\"") for k in raw.split(",")]
        keywords = [k for k in keywords if k]
        if keywords:
            constraints.append({
                "type": "include_keywords",
                "params": {"keywords": keywords},
                "description": f"Response must include keywords: {keywords}",
            })

    # --- Exclude keywords ---
    for m in re.finditer(
        r"(?:do not|don't|not)\s+include keywords?\s*\[([^\]]+)\]",
        text, re.IGNORECASE,
    ):
        raw = m.group(1)
        keywords = [k.strip().strip("'\"") for k in raw.split(",")]
        keywords = [k for k in keywords if k]
        if keywords:
            constraints.append({
                "type": "exclude_keywords",
                "params": {"keywords": keywords},
                "description": f"Response must NOT include keywords: {keywords}",
            })

    # --- Word frequency ("the word X should appear at least N times") ---
    for m in re.finditer(
        r"the word\s+['\"]?(\w+)['\"]?\s+should appear at least\s+(\d+)\s+times?",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "word_frequency",
            "params": {"word": m.group(1), "min_count": int(m.group(2))},
            "description": f"Word '{m.group(1)}' must appear at least {m.group(2)} times",
        })

    # --- Letter frequency ("letter X should appear at least N times") ---
    for m in re.finditer(
        r"(?:the )?letter\s+['\"]?([a-zA-Z])['\"]?\s+should appear at least\s+(\d+)\s+times?",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "letter_frequency",
            "params": {"letter": m.group(1), "min_count": int(m.group(2))},
            "description": f"Letter '{m.group(1)}' must appear at least {m.group(2)} times",
        })

    # --- Bullet points ---
    for m in re.finditer(
        r"(?:contain|have|include)\s+(?:exactly\s+)?(\d+)\s+bullet\s*points?",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "bullet_points",
            "params": {"count": int(m.group(1))},
            "description": f"Response must contain exactly {m.group(1)} bullet points",
        })

    # --- Sentence count ---
    for m in re.finditer(
        r"(?:contain|have|response.*)\s*(exactly|at least|at most|no more than|less than|more than|fewer than)\s+(\d+)\s+sentences?",
        text, re.IGNORECASE,
    ):
        op_map = {
            "exactly": "exactly", "at least": "at_least",
            "at most": "at_most", "no more than": "at_most",
            "less than": "less_than", "fewer than": "less_than",
            "more than": "more_than",
        }
        constraints.append({
            "type": "sentence_count",
            "params": {"op": op_map.get(m.group(1).lower(), "exactly"), "count": int(m.group(2))},
            "description": f"Response must have {m.group(1)} {m.group(2)} sentences",
        })

    # --- Paragraph count ---
    for m in re.finditer(
        r"(?:contain|have|response.*)\s*(exactly|at least|at most|no more than)\s+(\d+)\s+paragraphs?",
        text, re.IGNORECASE,
    ):
        op_map = {
            "exactly": "exactly", "at least": "at_least",
            "at most": "at_most", "no more than": "at_most",
        }
        constraints.append({
            "type": "paragraph_count",
            "params": {"op": op_map.get(m.group(1).lower(), "exactly"), "count": int(m.group(2))},
            "description": f"Response must have {m.group(1)} {m.group(2)} paragraphs",
        })

    # --- Word count ---
    for m in re.finditer(
        r"(?:contain|have|response.*)\s*(exactly|at least|at most|no more than|less than|more than)\s+(\d+)\s+words?",
        text, re.IGNORECASE,
    ):
        op_map = {
            "exactly": "exactly", "at least": "at_least",
            "at most": "at_most", "no more than": "at_most",
            "less than": "less_than", "more than": "more_than",
        }
        constraints.append({
            "type": "word_count",
            "params": {"op": op_map.get(m.group(1).lower(), "exactly"), "count": int(m.group(2))},
            "description": f"Response must have {m.group(1)} {m.group(2)} words",
        })

    # --- Placeholders ---
    for m in re.finditer(
        r"(?:at least|contain)\s+(\d+)\s+placeholders?\s+(?:represented by\s+)?square brackets",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "placeholders",
            "params": {"min_count": int(m.group(1))},
            "description": f"Response must contain at least {m.group(1)} [placeholders]",
        })

    # --- JSON format ---
    if re.search(
        r"(?:in JSON format|as (?:a )?JSON|output.*JSON|valid JSON|response.*JSON)",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "json_format",
            "params": {},
            "description": "Response must be valid JSON",
        })

    # --- Language ---
    for m in re.finditer(
        r"(?:your (?:entire )?response|answer|reply)\s+should be in\s+(\w+)",
        text, re.IGNORECASE,
    ):
        lang = m.group(1)
        if lang.lower() not in ("a", "the", "an", "this", "that"):
            constraints.append({
                "type": "language",
                "params": {"language": lang},
                "description": f"Response should be in {lang}",
            })

    # --- End with ---
    for m in re.finditer(
        r"(?:end|finish|conclude)\s+(?:your\s+)?(?:response|answer|reply)\s+with\s+['\"]([^'\"]+)['\"]",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "end_with",
            "params": {"target": m.group(1)},
            "description": f"Response must end with '{m.group(1)}'",
        })

    # --- Start with ---
    for m in re.finditer(
        r"(?:start|begin)\s+(?:your\s+)?(?:response|answer|reply)\s+with\s+['\"]([^'\"]+)['\"]",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "start_with",
            "params": {"target": m.group(1)},
            "description": f"Response must start with '{m.group(1)}'",
        })

    # --- Postscript ---
    if re.search(
        r"(?:include|end with|add)\s+(?:a\s+)?(?:postscript|P\.?S\.?|P\.?P\.?S\.?)",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "postscript",
            "params": {},
            "description": "Response must include a postscript",
        })

    # --- Title ---
    if re.search(r"wrap.*title.*<<|title.*<<.*>>|<<.*>>.*title", text, re.IGNORECASE):
        constraints.append({
            "type": "title",
            "params": {},
            "description": "Response must include a title in <<>>",
        })

    # --- Sections ---
    for m in re.finditer(
        r"(?:at least|exactly)\s+(\d+)\s+(?:sections?|parts?)\s+(?:with|each)",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "sections",
            "params": {"min_count": int(m.group(1))},
            "description": f"Response must have at least {m.group(1)} sections",
        })

    # --- Highlighted sections ---
    for m in re.finditer(
        r"(?:at least|exactly)\s+(\d+)\s+(?:highlighted|bold|italic)\s+sections?",
        text, re.IGNORECASE,
    ):
        constraints.append({
            "type": "highlighted",
            "params": {"min_count": int(m.group(1))},
            "description": f"Response must have at least {m.group(1)} highlighted sections",
        })

    return constraints


# ---------------------------------------------------------------------------
# Checker dispatch
# ---------------------------------------------------------------------------

CHECKER_MAP = {
    "all_caps": _check_all_caps,
    "all_lowercase": _check_all_lowercase,
    "capital_word_frequency": _check_capital_word_frequency,
    "forbidden_char": _check_forbidden_char,
    "include_keywords": _check_include_keywords,
    "exclude_keywords": _check_exclude_keywords,
    "word_frequency": _check_word_frequency,
    "letter_frequency": _check_letter_frequency,
    "bullet_points": _check_bullet_points,
    "sentence_count": _check_sentence_count,
    "paragraph_count": _check_paragraph_count,
    "word_count": _check_word_count,
    "placeholders": _check_placeholders,
    "json_format": _check_json_format,
    "language": _check_language,
    "end_with": _check_end_with,
    "start_with": _check_start_with,
    "no_commas": _check_no_commas,
    "postscript": _check_postscript,
    "sections": _check_sections,
    "highlighted": _check_highlighted,
    "title": _check_title,
}


def extract_and_check_all(
    prompt: str, response: str
) -> List[ConstraintResult]:
    """Extract constraints from prompt and check each one against the response.

    Returns a list of ConstraintResult objects.
    """
    constraints = extract_constraints(prompt)
    results = []
    for c in constraints:
        checker = CHECKER_MAP.get(c["type"])
        if checker is None:
            continue
        satisfied = checker(response, c["params"])
        results.append(
            ConstraintResult(
                constraint_type=c["type"],
                description=c["description"],
                satisfied=satisfied,
                params=c["params"],
            )
        )
    return results


def compute_scores(
    prompt: str, response: str
) -> dict:
    """Compute IF scores for a single (prompt, response) pair.

    Returns:
        dict with:
          - prompt_level_acc: 1 if ALL constraints satisfied, else 0
          - inst_level_acc: list of bools (per-constraint)
          - num_constraints: total number of detected constraints
    """
    results = extract_and_check_all(prompt, response)
    if not results:
        # No constraints detected — count as pass
        return {
            "prompt_level_acc": 1,
            "inst_level_acc": [],
            "num_constraints": 0,
        }
    satisfied_list = [r.satisfied for r in results]
    return {
        "prompt_level_acc": int(all(satisfied_list)),
        "inst_level_acc": satisfied_list,
        "num_constraints": len(results),
    }
