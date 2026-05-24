# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 05b_run_summary_rootcause_agents
# MAGIC **Purpose:**
# MAGIC Generate issue summaries and likely root causes for reviewed issues using Azure OpenAI.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType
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

INPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.detection_agents_reviewed"
OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.summary_rootcause_reports"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
OUTPUT_PATH = f"{GOLD_BASE_PATH}/summary_rootcause_reports"

# Azure OpenAI
AOAI_ENDPOINT = dbutils.secrets.get("aoai-scope", "aoai-endpoint")
AOAI_API_KEY = dbutils.secrets.get("aoai-scope", "aoai-api-key")
AOAI_DEPLOYMENT = dbutils.secrets.get("aoai-scope", "aoai-deployment-name")

# Use the API version that works with your standard online deployment
AOAI_API_VERSION = "2024-10-21"

MAX_ROWS_TO_PROCESS = 5000
TEMPERATURE = 0.2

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

def build_prompt_payload(row: dict) -> str:
    payload = {
        "sales_sk": row.get("sales_sk"),
        "sales_id": row.get("sales_id"),
        "issue_type": row.get("issue_type"),
        "table_name": row.get("table_name"),
        "severity": row.get("severity"),
        "affected_records": row.get("affected_records"),
        "issue_description": row.get("issue_description"),
        "assigned_agent": row.get("assigned_agent"),
        "agent_focus": row.get("agent_focus"),
        "agent_note": row.get("agent_note"),
    }
    return json.dumps(payload, default=str)

def extract_json_block(text: str) -> dict:
    """
    Safely parse JSON from model output.
    Handles plain JSON and JSON wrapped in markdown fences.
    """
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
# MAGIC **optional connectivity test**

# COMMAND ----------

test_response = client.chat.completions.create(
    model=AOAI_DEPLOYMENT,
    messages=[
        {"role": "system", "content": "You are a test assistant."},
        {"role": "user", "content": "Reply with OK in plain text."}
    ],
    temperature=0
)

print(test_response.choices[0].message.content)

# COMMAND ----------

# MAGIC %md
# MAGIC **read reviewed issues**

# COMMAND ----------

df_input = spark.table(INPUT_TBL).limit(MAX_ROWS_TO_PROCESS)

print("Input issue rows:", df_input.count())
display(df_input.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **define generation function**

# COMMAND ----------

def generate_summary_and_root_cause(row_dict: dict) -> dict:
    user_payload = build_prompt_payload(row_dict)

    system_prompt = """
You are a data quality triage assistant for analytics engineering workflows.

Task:
1. Write a concise issue summary in 1-2 sentences.
2. Write a likely root cause in 1-2 sentences.

Rules:
- Use only the provided issue context.
- Be practical and engineering-oriented.
- Do not mention AI.
- Do not invent systems, tables, pipelines, or business details not present in the input.
- Keep the writing concise and production-appropriate.

Return valid JSON with exactly these keys:
{
  "issue_summary": "...",
  "likely_root_cause": "..."
}
"""

    response = client.chat.completions.create(
        model=AOAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload}
        ],
        temperature=TEMPERATURE
    )

    content = response.choices[0].message.content
    parsed = extract_json_block(content)

    return {
        "issue_summary": parsed.get("issue_summary"),
        "likely_root_cause": parsed.get("likely_root_cause")
    }

# COMMAND ----------

# MAGIC %md
# MAGIC **collect rows for LLM processing**

# COMMAND ----------

input_rows = [r.asDict(recursive=True) for r in df_input.collect()]
print("Rows collected for LLM processing:", len(input_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **run summary and root-cause generation**

# COMMAND ----------

llm_results = []

for row in input_rows:
    try:
        generated = generate_summary_and_root_cause(row)

        llm_results.append({
            "sales_sk": row.get("sales_sk"),
            "sales_id": safe_str(row.get("sales_id")),
            "issue_type": safe_str(row.get("issue_type")),
            "table_name": safe_str(row.get("table_name")),
            "severity": safe_str(row.get("severity")),
            "affected_records": row.get("affected_records"),
            "assigned_agent": safe_str(row.get("assigned_agent")),
            "agent_focus": safe_str(row.get("agent_focus")),
            "agent_note": safe_str(row.get("agent_note")),
            "issue_description": safe_str(row.get("issue_description")),
            "issue_summary": safe_str(generated.get("issue_summary")),
            "likely_root_cause": safe_str(generated.get("likely_root_cause")),
            "_summary_rootcause_generated_at_utc": datetime.utcnow().isoformat(),
            "_summary_rootcause_run_ts": RUN_TS,
            "_generation_status": "SUCCESS",
            "_generation_error": None
        })

    except Exception as e:
        llm_results.append({
            "sales_sk": row.get("sales_sk"),
            "sales_id": safe_str(row.get("sales_id")),
            "issue_type": safe_str(row.get("issue_type")),
            "table_name": safe_str(row.get("table_name")),
            "severity": safe_str(row.get("severity")),
            "affected_records": row.get("affected_records"),
            "assigned_agent": safe_str(row.get("assigned_agent")),
            "agent_focus": safe_str(row.get("agent_focus")),
            "agent_note": safe_str(row.get("agent_note")),
            "issue_description": safe_str(row.get("issue_description")),
            "issue_summary": None,
            "likely_root_cause": None,
            "_summary_rootcause_generated_at_utc": datetime.utcnow().isoformat(),
            "_summary_rootcause_run_ts": RUN_TS,
            "_generation_status": "FAILED",
            "_generation_error": str(e)
        })

print("LLM processing completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC **create output dataframe**

# COMMAND ----------

output_schema = StructType([
    StructField("sales_sk", LongType(), True),
    StructField("sales_id", StringType(), True),
    StructField("issue_type", StringType(), True),
    StructField("table_name", StringType(), True),
    StructField("severity", StringType(), True),
    StructField("affected_records", LongType(), True),
    StructField("assigned_agent", StringType(), True),
    StructField("agent_focus", StringType(), True),
    StructField("agent_note", StringType(), True),
    StructField("issue_description", StringType(), True),
    StructField("issue_summary", StringType(), True),
    StructField("likely_root_cause", StringType(), True),
    StructField("_summary_rootcause_generated_at_utc", StringType(), True),
    StructField("_summary_rootcause_run_ts", StringType(), True),
    StructField("_generation_status", StringType(), True),
    StructField("_generation_error", StringType(), True),
])

df_output = spark.createDataFrame(llm_results, schema=output_schema)
display(df_output.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **write output**

# COMMAND ----------

(
    df_output.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)

print("Summary/root-cause output written successfully:")
print(OUTPUT_TBL, "->", OUTPUT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

summary_rows = [
    ("summary_rootcause_reports", spark.table(OUTPUT_TBL).count()),
]

summary_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_summary = spark.createDataFrame(summary_rows, schema=summary_schema)
display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **generation status summary**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .groupBy("_generation_status", "issue_type", "severity")
         .count()
         .orderBy("_generation_status", "issue_type")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample output checks**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .select(
             "sales_id",
             "issue_type",
             "severity",
             "assigned_agent",
             "issue_summary",
             "likely_root_cause",
             "_generation_status",
             "_generation_error"
         )
         .limit(25)
)