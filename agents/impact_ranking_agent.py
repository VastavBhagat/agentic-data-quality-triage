from utils.state_models import WorkflowState


HIGH_SENSITIVITY = {
    "revenue_anomaly_detected",
    "transaction_volume_anomaly_detected",
    "business_rule_violation_detected",
    "duplicate_transaction_detected",
}

MEDIUM_HIGH_SENSITIVITY = {
    "missing_dimension_reference_detected",
    "join_explosion_indicator_detected",
    "timestamp_date_issue_detected",
}

MEDIUM_SENSITIVITY = {
    "missing_business_attribute_detected",
    "gradual_quality_degradation_detected",
}


def impact_ranking_agent(state: WorkflowState) -> WorkflowState:
    path = list(state.get("orchestration_path", []))
    path.append("impact_rank")

    severity = state.get("severity")
    affected_records = state.get("affected_records") or 0
    issue_type = state.get("issue_type")
    table_name = state.get("table_name")

    severity_score = 5.0 if severity == "high" else 3.0 if severity == "medium" else 1.0

    if affected_records >= 50:
        volume_score = 5.0
    elif affected_records >= 20:
        volume_score = 4.0
    elif affected_records >= 10:
        volume_score = 3.0
    elif affected_records >= 5:
        volume_score = 2.0
    else:
        volume_score = 1.0

    if issue_type in HIGH_SENSITIVITY:
        issue_type_score = 5.0
    elif issue_type in MEDIUM_HIGH_SENSITIVITY:
        issue_type_score = 4.0
    elif issue_type in MEDIUM_SENSITIVITY:
        issue_type_score = 3.0
    else:
        issue_type_score = 2.0

    table_score = (
        5.0 if table_name == "fact_sales_normalized_final_injected"
        else 4.0 if table_name == "fact_sales_denormalized_final_injected"
        else 2.0
    )

    impact_score = round(
        (severity_score * 0.35) +
        (volume_score * 0.20) +
        (issue_type_score * 0.30) +
        (table_score * 0.15),
        3,
    )

    if impact_score >= 4.5:
        impact_label = "critical"
    elif impact_score >= 3.7:
        impact_label = "high"
    elif impact_score >= 2.8:
        impact_label = "medium"
    else:
        impact_label = "low"

    return {
        "impact_score": impact_score,
        "impact_label": impact_label,
        "orchestration_path": path,
    }