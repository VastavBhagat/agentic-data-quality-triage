import json

from utils.state_models import WorkflowState
from utils.prompts import recommendation_report_system_prompt
from utils.retrieval_utils import extract_json_block, safe_str


def recommendation_report_agent(
    state: WorkflowState,
    client,
    deployment: str,
    temperature: float = 0.2,
) -> WorkflowState:
    path = list(state.get("orchestration_path", []))
    path.append("recommendation_report")

    payload = {
        "workflow_name": state.get("workflow_name"),
        "sales_id": state.get("sales_id"),
        "issue_type": state.get("issue_type"),
        "table_name": state.get("table_name"),
        "severity": state.get("severity"),
        "impact_score": state.get("impact_score"),
        "impact_label": state.get("impact_label"),
        "affected_records": state.get("affected_records"),
        "assigned_agent": state.get("assigned_agent"),
        "issue_summary": state.get("issue_summary"),
        "likely_root_cause": state.get("likely_root_cause"),
        "retrieved_context": state.get("retrieved_context_text", ""),
    }

    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": recommendation_report_system_prompt()},
                {"role": "user", "content": json.dumps(payload, default=str)},
            ],
            temperature=temperature,
        )

        parsed = extract_json_block(response.choices[0].message.content)

        return {
            "recommendation": safe_str(parsed.get("recommendation")),
            "validation_sql": safe_str(parsed.get("validation_sql")),
            "final_report": safe_str(parsed.get("final_report")),
            "orchestration_path": path,
            "generation_status": "SUCCESS",
            "generation_error": None,
        }
    except Exception as e:
        return {
            "recommendation": None,
            "validation_sql": None,
            "final_report": None,
            "orchestration_path": path,
            "generation_status": "FAILED",
            "generation_error": str(e),
        }