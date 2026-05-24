from typing import Dict, Any, List

from utils.state_models import WorkflowState
from utils.retrieval_utils import (
    build_retrieved_context_text,
    dot_product,
    normalize_vector,
    safe_str,
)


def retrieval_agent(
    state: WorkflowState,
    client,
    embedding_deployment: str,
    retrieval_index_rows: List[Dict[str, Any]],
    top_k: int = 3,
) -> WorkflowState:
    path = list(state.get("orchestration_path", []))
    path.append("retrieve_context")

    query_text = " | ".join([
        f"Issue type: {safe_str(state.get('issue_type')) or ''}",
        f"Table: {safe_str(state.get('table_name')) or ''}",
        f"Severity: {safe_str(state.get('severity')) or ''}",
        f"Impact label: {safe_str(state.get('impact_label')) or ''}",
        f"Summary: {safe_str(state.get('issue_summary')) or ''}",
        f"Likely root cause: {safe_str(state.get('likely_root_cause')) or ''}",
        f"Assigned agent: {safe_str(state.get('assigned_agent')) or ''}",
    ])

    try:
        embedding_response = client.embeddings.create(
            model=embedding_deployment,
            input=[query_text],
        )

        query_vector = normalize_vector(embedding_response.data[0].embedding)

        scored_chunks = []
        for row in retrieval_index_rows:
            chunk_vector = row["embedding_vector_normalized"]
            score = dot_product(query_vector, chunk_vector)
            scored_chunks.append({"score": float(score), "row": row})

        top_matches = sorted(scored_chunks, key=lambda x: x["score"], reverse=True)[:top_k]

        context_rows = []
        for match in top_matches:
            row = match["row"]
            context_rows.append({
                "retrieved_doc_category": row.get("doc_category"),
                "retrieved_doc_title": row.get("doc_title"),
                "retrieved_chunk_text": row.get("chunk_text"),
                "similarity_score": round(float(match["score"]), 6),
            })

        return {
            "retrieved_context_rows": context_rows,
            "retrieved_context_count": len(context_rows),
            "retrieved_context_text": build_retrieved_context_text(context_rows, top_k),
            "orchestration_path": path,
        }
    except Exception as e:
        return {
            "retrieved_context_rows": [],
            "retrieved_context_count": 0,
            "retrieved_context_text": "",
            "orchestration_path": path,
            "generation_status": "FAILED",
            "generation_error": str(e),
        }