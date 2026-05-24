import json
import os
import re
from typing import Optional


import pandas as pd
import streamlit as st
from databricks import sql
from openai import AzureOpenAI


st.set_page_config(page_title="Issue Resolution Assistant", page_icon="🤖", layout="wide")

st.title("🤖 Issue Resolution Assistant")
st.caption("AI copilot for issue investigation, validation, remediation, and grouped alert triage")


ISSUE_SEARCH_TABLE = "dq_catalog.gold.streamlit_issue_search"
ISSUE_DETAIL_TABLE = "dq_catalog.gold.streamlit_issue_detail"
CHAT_CONTEXT_TABLE = "dq_catalog.gold.streamlit_chat_context"
ALERT_QUEUE_TABLE = "dq_catalog.gold.logicapps_alert_queue"
ALL_RESULTS_TABLE = "dq_catalog.gold.langgraph_multi_agent_rag_results"

ISSUE_TYPE_KEYWORDS = {
    "duplicate_transaction_detected": [
        "duplicate", "duplicates", "duplicate transaction", "duplicate transactions"
    ],
    "transaction_volume_anomaly_detected": [
        "transaction volume", "volume anomaly", "volume anomalies", "volume"
    ],
    "revenue_anomaly_detected": [
        "revenue anomaly", "revenue anomalies", "revenue"
    ],
    "business_rule_violation_detected": [
        "business rule", "rule violation", "business rule violation"
    ],
    "missing_dimension_reference_detected": [
        "missing dimension", "missing reference", "dimension reference", "missing dimension reference"
    ],
}

SUGGESTED_QUESTIONS = [
    "Show critical grouped alerts",
    "How do I investigate duplicate transactions?",
    "Give me validation SQL for missing dimension references",
    "What should I do for high priority issues?",
    "Summarize likely root causes for revenue anomalies",
]

ASSISTANT_SYSTEM_PROMPT = """
You are an AI-assisted incident resolution copilot for analytics engineers.

Your responsibilities:
- explain what happened for a data quality issue or grouped alert
- summarize likely root causes
- recommend the next best investigation step
- provide or explain validation SQL when it exists in context
- suggest practical remediation guidance
- keep answers grounded only in the provided internal context

Rules:
- do not discuss workflow benchmarking, model evaluation, or project comparison
- prioritize issue resolution and operational clarity
- if a specific sales_id is present, answer specifically for that issue first
- if grouped alerts are relevant, summarize them by impact and issue family
- only provide validation SQL when it explicitly appears in retrieved issue detail context
- do not reuse SQL from unrelated issue families
- for grouped alert summaries, prefer issue-family guidance over row-level SQL
- if context is insufficient, say exactly what is missing
- do not invent tables, columns, or issue details not present in context

Preferred response format:
1. What happened
2. Likely cause
3. What to check next
4. Validation SQL
5. Recommended fix
6. Risk if ignored
""".strip()


def get_env(name: str, default: Optional[str] = None) -> str:
    value = os.getenv(name, default)
    if value is None or value == "":
        raise ValueError(f"Missing required environment variable: {name}")
    return value


@st.cache_resource
def get_connection():
    host = get_env("DATABRICKS_HOST")
    http_path = get_env("DATABRICKS_HTTP_PATH")
    token = get_env("DATABRICKS_TOKEN")

    return sql.connect(
        server_hostname=host,
        http_path=http_path,
        access_token=token,
    )


@st.cache_resource
def get_aoai_client():
    endpoint = get_env("AOAI_ENDPOINT")
    api_key = get_env("AOAI_API_KEY")
    api_version = os.getenv("AOAI_API_VERSION", "2024-10-21")

    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )


@st.cache_data(ttl=120)
def run_query(query: str) -> pd.DataFrame:
    conn = get_connection()
    with conn.cursor() as cursor:
        cursor.execute(query)
        rows = cursor.fetchall()
        cols = [d[0] for d in cursor.description]
    return pd.DataFrame(rows, columns=cols)


def esc(value: str) -> str:
    return value.replace("'", "''")


def dataframe_to_records_text(df: pd.DataFrame, max_rows: int = 10) -> str:
    if df.empty:
        return "No rows found."
    subset = df.head(max_rows).fillna("")
    records = subset.to_dict(orient="records")
    return json.dumps(records, indent=2, default=str)


def extract_sales_id(user_question: str) -> Optional[str]:
    patterns = [
        r"\bSALES[_-]?\d+\b",
        r"\bsales[_-]?\d+\b",
        r"\b[A-Za-z]+[_-]\d{4,}\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_question, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def detect_issue_family(user_question: str) -> Optional[str]:
    q = user_question.lower()
    for issue_type, keywords in ISSUE_TYPE_KEYWORDS.items():
        if any(keyword in q for keyword in keywords):
            return issue_type
    return None


def detect_intent(user_question: str) -> str:
    q = user_question.lower()

    if extract_sales_id(user_question):
        return "specific_issue"

    if any(x in q for x in [
        "critical grouped alerts",
        "critical alerts",
        "grouped alerts",
        "high priority issues",
        "what should i do first",
        "what should i do for high priority issues",
    ]):
        return "grouped_alert_summary"

    if detect_issue_family(user_question):
        return "issue_family"

    return "general_resolution_help"


@st.cache_data(ttl=120)
def get_distinct_values(column_name: str, table_name: str) -> list[str]:
    query = f"SELECT DISTINCT {column_name} FROM {table_name} WHERE {column_name} IS NOT NULL ORDER BY {column_name}"
    df = run_query(query)
    return df[column_name].astype(str).tolist() if not df.empty else []


@st.cache_data(ttl=120)
def get_issue_search_results(
    search_text: str,
    severity: str,
    impact_label: str,
    assigned_agent: str,
) -> pd.DataFrame:
    query = f"SELECT * FROM {ISSUE_SEARCH_TABLE} WHERE 1 = 1"

    if search_text:
        query += f" AND lower(search_text) LIKE '%{esc(search_text.lower())}%'"
    if severity != "All":
        query += f" AND severity = '{esc(severity)}'"
    if impact_label != "All":
        query += f" AND impact_label = '{esc(impact_label)}'"
    if assigned_agent != "All":
        query += f" AND assigned_agent = '{esc(assigned_agent)}'"

    query += " ORDER BY impact_label DESC, severity DESC, sales_id"
    return run_query(query)


@st.cache_data(ttl=120)
def get_issue_detail(sales_id: str) -> pd.DataFrame:
    query = f"SELECT * FROM {ISSUE_DETAIL_TABLE} WHERE upper(sales_id) = upper('{esc(sales_id)}') LIMIT 1"
    return run_query(query)


@st.cache_data(ttl=120)
def get_issue_family_examples(issue_type: str, limit: int = 5) -> pd.DataFrame:
    query = f"""
    SELECT sales_id, issue_type, severity, impact_label, assigned_agent, issue_summary,
           likely_root_cause, recommendation, validation_sql, final_report
    FROM {ISSUE_DETAIL_TABLE}
    WHERE issue_type = '{esc(issue_type)}'
    ORDER BY impact_label DESC, severity DESC, sales_id
    LIMIT {limit}
    """
    return run_query(query)


@st.cache_data(ttl=120)
def get_grouped_alerts(limit: int = 10) -> pd.DataFrame:
    query = f"""
    SELECT *
    FROM {ALERT_QUEUE_TABLE}
    ORDER BY max_impact_score DESC, issue_count DESC, issue_type
    LIMIT {limit}
    """
    return run_query(query)


@st.cache_data(ttl=120)
def get_grouped_alert_by_issue_type(issue_type: str) -> pd.DataFrame:
    query = f"""
    SELECT *
    FROM {ALERT_QUEUE_TABLE}
    WHERE issue_type = '{esc(issue_type)}'
    ORDER BY max_impact_score DESC, issue_count DESC
    LIMIT 3
    """
    return run_query(query)


@st.cache_data(ttl=120)
def get_chat_context() -> pd.DataFrame:
    query = f"SELECT * FROM {CHAT_CONTEXT_TABLE} ORDER BY context_type"
    return run_query(query)


@st.cache_data(ttl=120)
def get_top_issue_rows(limit: int = 8) -> pd.DataFrame:
    query = f"""
    SELECT sales_id, issue_type, severity, impact_label, assigned_agent, issue_summary,
           recommendation
    FROM {ISSUE_DETAIL_TABLE}
    ORDER BY impact_label DESC, severity DESC, sales_id
    LIMIT {limit}
    """
    return run_query(query)


@st.cache_data(ttl=120)
def get_total_triaged_issue_rows() -> int:
    query = f"SELECT COUNT(*) AS cnt FROM {ALL_RESULTS_TABLE}"
    df = run_query(query)
    return int(df.iloc[0]["cnt"]) if not df.empty else 0


def build_specific_issue_context(user_question: str, sales_id: str) -> str:
    detail_df = get_issue_detail(sales_id)
    alerts_df = get_grouped_alerts(limit=5)

    return f"""
Intent: specific_issue

User question:
{user_question}

Specific issue detail:
{dataframe_to_records_text(detail_df, max_rows=1)}

Relevant grouped alerts:
{dataframe_to_records_text(alerts_df, max_rows=5)}
""".strip()


def build_issue_family_context(user_question: str, issue_type: str) -> str:
    family_alert_df = get_grouped_alert_by_issue_type(issue_type)
    examples_df = get_issue_family_examples(issue_type, limit=5)

    return f"""
Intent: issue_family

User question:
{user_question}

Matched issue family:
{issue_type}

Grouped alert for this issue family:
{dataframe_to_records_text(family_alert_df, max_rows=3)}

Issue detail examples for this issue family:
{dataframe_to_records_text(examples_df, max_rows=5)}
""".strip()


def build_grouped_alert_context(user_question: str) -> str:
    alerts_df = get_grouped_alerts(limit=5)
    total_triaged = get_total_triaged_issue_rows()
    alertable_rows = int(alerts_df["issue_count"].sum()) if not alerts_df.empty else 0

    return f"""
Intent: grouped_alert_summary

User question:
{user_question}

Grouped alerts:
{dataframe_to_records_text(alerts_df, max_rows=5)}

Important note:
Total triaged issue rows = {total_triaged}
Alertable grouped-issue rows shown in grouped alerts = {alertable_rows}
Grouped alerts are only the high-priority alertable subset, not all triaged issues.
""".strip()


def build_general_context(user_question: str) -> str:
    alerts_df = get_grouped_alerts(limit=5)
    chat_context_df = get_chat_context()
    top_issue_rows_df = get_top_issue_rows(limit=8)

    return f"""
Intent: general_resolution_help

User question:
{user_question}

Top grouped alerts:
{dataframe_to_records_text(alerts_df, max_rows=5)}

General issue examples:
{dataframe_to_records_text(top_issue_rows_df, max_rows=8)}

Operational context blocks:
{dataframe_to_records_text(chat_context_df, max_rows=10)}
""".strip()


def build_assistant_context(user_question: str) -> str:
    intent = detect_intent(user_question)

    if intent == "specific_issue":
        sales_id = extract_sales_id(user_question)
        return build_specific_issue_context(user_question, sales_id)

    if intent == "issue_family":
        issue_type = detect_issue_family(user_question)
        return build_issue_family_context(user_question, issue_type)

    if intent == "grouped_alert_summary":
        return build_grouped_alert_context(user_question)

    return build_general_context(user_question)


def ask_assistant(user_question: str) -> str:
    client = get_aoai_client()
    deployment = get_env("AOAI_DEPLOYMENT")

    context_text = build_assistant_context(user_question)

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": ASSISTANT_SYSTEM_PROMPT},
            {"role": "user", "content": context_text},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content or "No response generated."


with st.sidebar:
    st.header("Filters")
    severity_options = ["All"] + get_distinct_values("severity", ISSUE_SEARCH_TABLE)
    impact_options = ["All"] + get_distinct_values("impact_label", ISSUE_SEARCH_TABLE)
    agent_options = ["All"] + get_distinct_values("assigned_agent", ISSUE_SEARCH_TABLE)

    selected_severity = st.selectbox("Severity", severity_options, index=0)
    selected_impact = st.selectbox("Impact label", impact_options, index=0)
    selected_agent = st.selectbox("Assigned agent", agent_options, index=0)
    search_text = st.text_input("Search issues", placeholder="sales_id, issue_type, table_name...")


assistant_tab, issues_tab, alerts_tab = st.tabs(["AI Chat", "Issue Explorer", "Grouped Alerts"])

with assistant_tab:
    st.subheader("AI-assisted engineer chat")
    st.write("Ask about issue resolution, recommendations, validation SQL, grouped alerts, or a specific sales_id.")

    top_controls_left, top_controls_right = st.columns([6, 1])

    with top_controls_left:
        cols = st.columns(len(SUGGESTED_QUESTIONS))
        for i, question in enumerate(SUGGESTED_QUESTIONS):
            if cols[i].button(question, use_container_width=True):
                st.session_state["pending_prompt"] = question

    with top_controls_right:
        if st.button("Clear chat", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state.pop("pending_prompt", None)
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    chat_container = st.container()

    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    chat_prompt = st.chat_input("Ask the issue resolution assistant...")
    if not chat_prompt and st.session_state.get("pending_prompt"):
        chat_prompt = st.session_state.pop("pending_prompt")

    if chat_prompt:
        st.session_state.messages.append({"role": "user", "content": chat_prompt})
        with st.chat_message("user"):
            st.markdown(chat_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_assistant(chat_prompt)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

with issues_tab:
    st.subheader("Issue Explorer")
    issue_search_df = get_issue_search_results(
        search_text=search_text,
        severity=selected_severity,
        impact_label=selected_impact,
        assigned_agent=selected_agent,
    )
    st.dataframe(issue_search_df, use_container_width=True, hide_index=True)

    if not issue_search_df.empty:
        sales_ids = issue_search_df["sales_id"].dropna().astype(str).tolist()
        selected_sales_id = st.selectbox("View issue detail for sales_id", sales_ids)
        if selected_sales_id:
            detail_df = get_issue_detail(selected_sales_id)
            st.subheader(f"Issue detail: {selected_sales_id}")
            st.dataframe(detail_df, use_container_width=True, hide_index=True)

            if not detail_df.empty:
                row = detail_df.iloc[0]
                rec = str(row.get("recommendation", ""))
                sql_text = str(row.get("validation_sql", ""))
                final_report = str(row.get("final_report", ""))

                st.markdown("### Recommendation")
                st.write(rec)
                st.download_button(
                    "Copy recommendation",
                    data=rec,
                    file_name=f"recommendation_{selected_sales_id}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

                st.markdown("### Validation SQL")
                st.code(sql_text, language="sql")
                st.download_button(
                    "Copy validation SQL",
                    data=sql_text,
                    file_name=f"validation_sql_{selected_sales_id}.sql",
                    mime="text/plain",
                    use_container_width=True,
                )

                st.markdown("### Final report")
                st.write(final_report)
                st.download_button(
                    "Copy final report",
                    data=final_report,
                    file_name=f"final_report_{selected_sales_id}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

with alerts_tab:
    st.subheader("Grouped Alerts")
    st.caption("Grouped Alerts shows only the high-priority alertable subset, not all triaged issue rows.")

    alert_df = get_grouped_alerts(limit=50)
    st.dataframe(alert_df, use_container_width=True, hide_index=True)

    total_triaged_rows = get_total_triaged_issue_rows()
    alertable_rows = int(alert_df["issue_count"].sum()) if not alert_df.empty else 0

    if not alert_df.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Grouped alerts", int(alert_df.shape[0]))
        c2.metric("Alertable issue rows", alertable_rows)
        c3.metric("Total triaged issue rows", total_triaged_rows)
        c4.metric("Max grouped impact", float(alert_df["max_impact_score"].max()))