from utils.state_models import WorkflowState


DATA_QUALITY_ISSUE_TYPES = {
    "duplicate_transaction_detected",
    "missing_dimension_reference_detected",
    "missing_business_attribute_detected",
    "business_rule_violation_detected",
}

DRIFT_ISSUE_TYPES = {
    "gradual_quality_degradation_detected",
}

ANOMALY_ISSUE_TYPES = {
    "transaction_volume_anomaly_detected",
    "revenue_anomaly_detected",
    "timestamp_date_issue_detected",
    "join_explosion_indicator_detected",
}


def route_issue_agent(state: WorkflowState) -> WorkflowState:
    path = list(state.get("orchestration_path", []))
    path.append("route_issue")

    issue_type = state.get("issue_type")

    if issue_type in DATA_QUALITY_ISSUE_TYPES:
        assigned_agent = "data_quality_check_agent"
        agent_focus = "structured data quality findings"
        agent_note = (
            "Structured data quality issue involving duplicates, missing references, "
            "missing attributes, or invalid values."
        )
    elif issue_type in DRIFT_ISSUE_TYPES:
        assigned_agent = "drift_detection_agent"
        agent_focus = "distribution and reporting degradation"
        agent_note = (
            "Drift or progressive degradation issue affecting reporting behavior over time."
        )
    elif issue_type in ANOMALY_ISSUE_TYPES:
        assigned_agent = "anomaly_detection_agent"
        agent_focus = "business metric and anomaly findings"
        agent_note = (
            "Business-facing anomaly likely affecting revenue, volume, dates, or row behavior."
        )
    else:
        assigned_agent = "unclassified_agent"
        agent_focus = "unclassified"
        agent_note = "Issue could not be cleanly assigned to a known analytical handling group."

    return {
        "assigned_agent": assigned_agent,
        "agent_focus": agent_focus,
        "agent_note": agent_note,
        "orchestration_path": path,
        "generation_status": "RUNNING",
    }