from typing import TypedDict, Optional, List, Dict, Any


class WorkflowState(TypedDict, total=False):
    workflow_name: str
    run_ts: str

    sales_sk: Optional[int]
    sales_id: Optional[str]
    issue_type: Optional[str]
    table_name: Optional[str]
    severity: Optional[str]
    affected_records: Optional[int]

    assigned_agent: Optional[str]
    agent_focus: Optional[str]
    agent_note: Optional[str]

    impact_score: Optional[float]
    impact_label: Optional[str]

    issue_summary: Optional[str]
    likely_root_cause: Optional[str]

    retrieved_context_rows: List[Dict[str, Any]]
    retrieved_context_count: int
    retrieved_context_text: str

    recommendation: Optional[str]
    validation_sql: Optional[str]
    final_report: Optional[str]

    orchestration_path: List[str]
    generation_status: str
    generation_error: Optional[str]