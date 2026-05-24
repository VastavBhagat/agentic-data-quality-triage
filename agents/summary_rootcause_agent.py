import json

from utils.state_models import WorkflowState
from utils.prompts import summary_rootcause_system_prompt
from utils.retrieval_utils import extract_json_block, safe_str


def summary_rootcause_agent(
    state: WorkflowState,
    client,
    deployment: str,
    temperature: float = 0.2,
) -> WorkflowState:
    path = list(state.get("orchestration_path", []))
    path.append("summary_rootcause")

    payload = {
        "sales_sk": state.get("sales_sk"),
        "sales_id": state.get("sales_id"),
        "issue_type": state.get("issue_type"),
        "table_name": state.get("table_name"),
        "severity": state.get("severity"),
        "affected_records": state.get("affected_records"),
        "assigned_agent": state.get("assigned_agent"),
        "agent_focus": state.get("agent_focus"),
        "agent_note": state.get("agent_note"),
    }

    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": summary_rootcause_system_prompt()},
                {"role": "user", "content": json.dumps(payload, default=str)},
            ],
            temperature=temperature,
        )

        parsed = extract_json_block(response.choices[0].message.content)

        return {
            "issue_summary": safe_str(parsed.get("issue_summary")),
            "likely_root_cause": safe_str(parsed.get("likely_root_cause")),
            "orchestration_path": path,
        }
    except Exception as e:
        return {
            "issue_summary": None,
            "likely_root_cause": None,
            "orchestration_path": path,
            "generation_status": "FAILED",
            "generation_error": str(e),
        }