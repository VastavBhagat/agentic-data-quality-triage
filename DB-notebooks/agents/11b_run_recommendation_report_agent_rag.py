# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 11b_run_recommendation_report_agent_rag
# MAGIC **Purpose:**
# MAGIC Generate recommendations, validation SQL, and final engineer-facing issue reports for the multi-agent + RAG workflow using retrieved context.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType, DoubleType, IntegerType
from datetime import datetime
from openai import AzureOpenAI
import json
import re

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

ISSUES_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.impact_ranked_issues"
RAG_RESULTS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_retrieval_results"

OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.final_issue_reports_multi_agent_rag"
SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.final_issue_report_summary_multi_agent_rag"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
OUTPUT_PATH = f"{GOLD_BASE_PATH}/final_issue_reports_multi_agent_rag"
SUMMARY_PATH = f"{GOLD_BASE_PATH}/final_issue_report_summary_multi_agent_rag"

AOAI_ENDPOINT = dbutils.secrets.get("aoai-scope", "aoai-endpoint")
AOAI_API_KEY = dbutils.secrets.get("aoai-scope", "aoai-api-key")
AOAI_DEPLOYMENT = dbutils.secrets.get("aoai-scope", "aoai-deployment-name")
AOAI_API_VERSION = "2024-10-21"

TOP_K_CONTEXT = 3
MAX_ISSUES_TO_PROCESS = 5000
TEMPERATURE = 0.2

WORKFLOW_NAME = "multi_agent_rag"

# COMMAND ----------

# MAGIC %md
# MAGIC **helper functions**

# COMMAND ----------

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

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

    json_text = cleaned[start:end + 1]
    return json.loads(json_text)

def build_retrieved_context_text(context_rows: list, top_k: int = 3) -> str:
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

def build_prompt_payload(issue_row: dict, context_rows: list) -> str:
    payload = {
        "workflow_name": WORKFLOW_NAME,
        "rank_position": issue_row.get("rank_position"),
        "sales_id": issue_row.get("sales_id"),
        "issue_type": issue_row.get("issue_type"),
        "table_name": issue_row.get("table_name"),
        "severity": issue_row.get("severity"),
        "impact_score": issue_row.get("impact_score"),
        "impact_label": issue_row.get("impact_label"),
        "affected_records": issue_row.get("affected_records"),
        "assigned_agent": issue_row.get("assigned_agent"),
        "issue_summary": issue_row.get("issue_summary"),
        "likely_root_cause": issue_row.get("likely_root_cause"),
        "retrieved_context": build_retrieved_context_text(context_rows, TOP_K_CONTEXT),
    }
    return json.dumps(payload, default=str)

# COMMAND ----------

# MAGIC %md
# MAGIC **initialize Azure OpenAI client**

# COMMAND ----------

client = AzureOpenAI(
    azure_endpoint=AOAI_ENDPOINT,
    api_key=AOAI_API_KEY,
    api_version=AOAI_API_VERSION,
)

print("Azure OpenAI client initialized.")
print("Deployment:", AOAI_DEPLOYMENT)
print("API version:", AOAI_API_VERSION)

# COMMAND ----------

# MAGIC %md
# MAGIC **connectivity test**

# COMMAND ----------

test_response = client.chat.completions.create(
    model=AOAI_DEPLOYMENT,
    messages=[
        {"role": "system", "content": "You are a test assistant."},
        {"role": "user", "content": "Return valid JSON with keys recommendation, validation_sql, final_report."}
    ],
    temperature=0
)

print(test_response.choices[0].message.content)

# COMMAND ----------

# MAGIC %md
# MAGIC **read inputs**

# COMMAND ----------

df_issues = spark.table(ISSUES_TBL).limit(MAX_ISSUES_TO_PROCESS)
df_rag = spark.table(RAG_RESULTS_TBL)

print("Ranked issue rows:", df_issues.count())
print("RAG result rows:", df_rag.count())

display(df_issues.limit(10))
display(df_rag.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **collect issue rows and RAG context**

# COMMAND ----------

issue_rows = [r.asDict(recursive=True) for r in df_issues.collect()]
rag_rows = [r.asDict(recursive=True) for r in df_rag.collect()]

rag_map = {}

for row in rag_rows:
    key = (row.get("rank_position"), row.get("sales_id"), row.get("issue_type"))
    rag_map.setdefault(key, []).append(row)

print("Issues collected:", len(issue_rows))
print("Issue-to-context keys:", len(rag_map))

# COMMAND ----------

# MAGIC %md
# MAGIC **define generation function**

# COMMAND ----------

def generate_recommendation_and_report(issue_row: dict, context_rows: list) -> dict:
    payload = build_prompt_payload(issue_row, context_rows)

    system_prompt = """
You are a data quality triage assistant for analytics engineering workflows.

Task:
1. Write a practical recommendation in 1-3 sentences.
2. Write a short validation SQL query suitable for investigation.
3. Write a concise final engineer-facing report in 3-5 sentences.

Rules:
- Use only the provided issue context and retrieved context.
- Use retrieved context to ground the response where relevant.
- Be practical, specific, and engineer-facing.
- Do not mention AI.
- Use exact issue context names where available.
- For transaction identifier validation, use sales_id, not transaction_id.
- Do not invent alternate column names.
- Do not invent tables or columns beyond what is already implied in the issue context.
- SQL should be short, readable, and focused on validation, not remediation.

Return valid JSON with exactly these keys:
{
  "recommendation": "...",
  "validation_sql": "...",
  "final_report": "..."
}
"""

    response = client.chat.completions.create(
        model=AOAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": payload}
        ],
        temperature=TEMPERATURE
    )

    content = response.choices[0].message.content
    parsed = extract_json_block(content)

    return {
        "recommendation": parsed.get("recommendation"),
        "validation_sql": parsed.get("validation_sql"),
        "final_report": parsed.get("final_report")
    }

# COMMAND ----------

# MAGIC %md
# MAGIC **run recommendation and report generation**

# COMMAND ----------

report_rows = []

for issue_row in issue_rows:
    key = (issue_row.get("rank_position"), issue_row.get("sales_id"), issue_row.get("issue_type"))
    context_rows = rag_map.get(key, [])

    try:
        generated = generate_recommendation_and_report(issue_row, context_rows)

        report_rows.append({
            "workflow_name": WORKFLOW_NAME,
            "rank_position": issue_row.get("rank_position"),
            "sales_sk": issue_row.get("sales_sk"),
            "sales_id": safe_str(issue_row.get("sales_id")),
            "issue_type": safe_str(issue_row.get("issue_type")),
            "table_name": safe_str(issue_row.get("table_name")),
            "severity": safe_str(issue_row.get("severity")),
            "affected_records": issue_row.get("affected_records"),
            "impact_score": issue_row.get("impact_score"),
            "impact_label": safe_str(issue_row.get("impact_label")),
            "assigned_agent": safe_str(issue_row.get("assigned_agent")),
            "issue_summary": safe_str(issue_row.get("issue_summary")),
            "likely_root_cause": safe_str(issue_row.get("likely_root_cause")),
            "recommendation": safe_str(generated.get("recommendation")),
            "validation_sql": safe_str(generated.get("validation_sql")),
            "final_report": safe_str(generated.get("final_report")),
            "retrieved_context_count": len(context_rows),
            "_report_generated_at_utc": datetime.utcnow().isoformat(),
            "_report_run_ts": RUN_TS,
            "_generation_status": "SUCCESS",
            "_generation_error": None
        })

    except Exception as e:
        report_rows.append({
            "workflow_name": WORKFLOW_NAME,
            "rank_position": issue_row.get("rank_position"),
            "sales_sk": issue_row.get("sales_sk"),
            "sales_id": safe_str(issue_row.get("sales_id")),
            "issue_type": safe_str(issue_row.get("issue_type")),
            "table_name": safe_str(issue_row.get("table_name")),
            "severity": safe_str(issue_row.get("severity")),
            "affected_records": issue_row.get("affected_records"),
            "impact_score": issue_row.get("impact_score"),
            "impact_label": safe_str(issue_row.get("impact_label")),
            "assigned_agent": safe_str(issue_row.get("assigned_agent")),
            "issue_summary": safe_str(issue_row.get("issue_summary")),
            "likely_root_cause": safe_str(issue_row.get("likely_root_cause")),
            "recommendation": None,
            "validation_sql": None,
            "final_report": None,
            "retrieved_context_count": len(context_rows),
            "_report_generated_at_utc": datetime.utcnow().isoformat(),
            "_report_run_ts": RUN_TS,
            "_generation_status": "FAILED",
            "_generation_error": str(e)
        })

print("Recommendation/report generation completed.")
print("Generated rows:", len(report_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **create final report DataFrame**

# COMMAND ----------

report_schema = StructType([
    StructField("workflow_name", StringType(), True),
    StructField("rank_position", IntegerType(), True),
    StructField("sales_sk", LongType(), True),
    StructField("sales_id", StringType(), True),
    StructField("issue_type", StringType(), True),
    StructField("table_name", StringType(), True),
    StructField("severity", StringType(), True),
    StructField("affected_records", LongType(), True),
    StructField("impact_score", DoubleType(), True),
    StructField("impact_label", StringType(), True),
    StructField("assigned_agent", StringType(), True),
    StructField("issue_summary", StringType(), True),
    StructField("likely_root_cause", StringType(), True),
    StructField("recommendation", StringType(), True),
    StructField("validation_sql", StringType(), True),
    StructField("final_report", StringType(), True),
    StructField("retrieved_context_count", IntegerType(), True),
    StructField("_report_generated_at_utc", StringType(), True),
    StructField("_report_run_ts", StringType(), True),
    StructField("_generation_status", StringType(), True),
    StructField("_generation_error", StringType(), True),
])

df_reports = spark.createDataFrame(report_rows, schema=report_schema)
display(df_reports.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **create summary output**

# COMMAND ----------

df_report_summary = (
    df_reports
    .groupBy("workflow_name", "_generation_status", "impact_label", "severity")
    .agg(
        F.count("*").alias("issue_count"),
        F.avg("impact_score").alias("avg_impact_score"),
        F.avg("retrieved_context_count").alias("avg_retrieved_context_count")
    )
    .withColumn("avg_impact_score", F.round(F.col("avg_impact_score"), 3))
    .withColumn("avg_retrieved_context_count", F.round(F.col("avg_retrieved_context_count"), 3))
    .orderBy("workflow_name", "_generation_status", "impact_label", "severity")
    .withColumn("_summary_created_at_utc", F.current_timestamp())
    .withColumn("_summary_run_ts", F.lit(RUN_TS))
)

display(df_report_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **write final report output**

# COMMAND ----------

(
    df_reports.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)

print("Final issue report table written successfully:")
print(OUTPUT_TBL, "->", OUTPUT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write summary output**

# COMMAND ----------

(
    df_report_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SUMMARY_PATH)
)

register_external_delta_table(SUMMARY_TBL, SUMMARY_PATH)

print("Final issue report summary written successfully:")
print(SUMMARY_TBL, "->", SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("final_issue_reports_multi_agent_rag", spark.table(OUTPUT_TBL).count()),
    ("final_issue_report_summary_multi_agent_rag", spark.table(SUMMARY_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **generation status counts**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .groupBy("workflow_name", "_generation_status", "impact_label", "severity")
         .count()
         .orderBy("workflow_name", "_generation_status", "impact_label", "severity")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample final report output**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .select(
             "workflow_name",
             "rank_position",
             "sales_id",
             "issue_type",
             "impact_label",
             "issue_summary",
             "likely_root_cause",
             "recommendation",
             "validation_sql",
             "final_report",
             "retrieved_context_count",
             "_generation_status"
         )
         .orderBy("rank_position")
         .limit(25)
)