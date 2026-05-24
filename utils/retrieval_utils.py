import json
import math
import re
from typing import List, Dict, Any


def safe_str(x):
    return None if x is None else str(x)


def extract_json_block(text: str) -> dict:
    if text is None:
        raise ValueError("Empty model response")

    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Could not locate JSON object in response: {text}")

    return json.loads(cleaned[start:end + 1])


def build_retrieved_context_text(context_rows: List[Dict[str, Any]], top_k: int = 3) -> str:
    if not context_rows:
        return ""

    lines = []
    for i, row in enumerate(context_rows[:top_k], start=1):
        lines.append(
            f"[Context {i}] Category: {row.get('retrieved_doc_category', '')} | "
            f"Title: {row.get('retrieved_doc_title', '')} | "
            f"Text: {row.get('retrieved_chunk_text', '')}"
        )
    return "\n".join(lines)


def dot_product(v1, v2):
    return float(sum(float(a) * float(b) for a, b in zip(v1, v2)))


def l2_norm(values):
    if not values:
        return 0.0
    return float(math.sqrt(sum(float(v) * float(v) for v in values)))


def normalize_vector(values):
    norm = l2_norm(values)
    if norm == 0.0:
        return [float(v) for v in values]
    return [float(v) / norm for v in values]