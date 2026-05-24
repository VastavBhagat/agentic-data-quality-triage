# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 13_run_langgraph_orchestration
# MAGIC **Purpose:**
# MAGIC Run the production LangGraph orchestration for the multi_agent_rag workflow.

# COMMAND ----------

# MAGIC %md
# MAGIC **install packages**

# COMMAND ----------

# MAGIC %pip install --upgrade \
# MAGIC   "typing_extensions>=4.13.0" \
# MAGIC   "langgraph" \
# MAGIC   "langchain-core" \
# MAGIC   "langchain" \
# MAGIC   "langchain-openai" \
# MAGIC   "langsmith"
# MAGIC
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

# DBTITLE 1,Cell 5
from datetime import datetime

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType,
    DoubleType, IntegerType
)

from utils.aoai_client import build_aoai_client
from graphs.multi_agent_rag_graph import build_multi_agent_rag_graph

# COMMAND ----------

# MAGIC %md
# MAGIC **config variables**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

ISSUES_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.issues_detected"
INDEX_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_retrieval_index"

OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.langgraph_multi_agent_rag_results"
SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.langgraph_multi_agent_rag_summary"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
OUTPUT_PATH = f"{GOLD_BASE_PATH}/langgraph_multi_agent_rag_results"
SUMMARY_PATH = f"{GOLD_BASE_PATH}/langgraph_multi_agent_rag_summary"

AOAI_ENDPOINT = dbutils.secrets.get("aoai-scope", "aoai-endpoint")
AOAI_API_KEY = dbutils.secrets.get("aoai-scope", "aoai-api-key")
AOAI_DEPLOYMENT = dbutils.secrets.get("aoai-scope", "aoai-deployment-name")
AOAI_EMBEDDING_DEPLOYMENT = dbutils.secrets.get("aoai-scope", "aoaiembedding-deployment-name")
AOAI_API_VERSION = "2024-10-21"

WORKFLOW_NAME = "multi_agent_rag"
TOP_K_CONTEXT = 3
TEMPERATURE = 0.2
MAX_ISSUES_TO_PROCESS = 5000

# COMMAND ----------

# MAGIC %md
# MAGIC **helper function**

# COMMAND ----------

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

# COMMAND ----------

# MAGIC %md
# MAGIC **AOAI client init**

# COMMAND ----------

client = build_aoai_client(
    endpoint=AOAI_ENDPOINT,
    api_key=AOAI_API_KEY,
    api_version=AOAI_API_VERSION,
)

print("Azure OpenAI client initialized.")
print("Chat deployment:", AOAI_DEPLOYMENT)
print("Embedding deployment:", AOAI_EMBEDDING_DEPLOYMENT)
print("Workflow:", WORKFLOW_NAME)

# COMMAND ----------

# MAGIC %md
# MAGIC **read input tables**

# COMMAND ----------

df_issues = spark.table(ISSUES_TBL).limit(MAX_ISSUES_TO_PROCESS)
df_index = spark.table(INDEX_TBL)

print("Detected issue rows:", df_issues.count())
print("Retrieval index rows:", df_index.count())

display(df_issues.limit(10))
display(df_index.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **collect issue_rows and retrieval_index_rows**

# COMMAND ----------

issue_rows = [r.asDict(recursive=True) for r in df_issues.collect()]
retrieval_index_rows = [r.asDict(recursive=True) for r in df_index.collect()]

print("Issues collected:", len(issue_rows))
print("Index rows collected:", len(retrieval_index_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **build LangGraph**

# COMMAND ----------

graph = build_multi_agent_rag_graph(
    client=client,
    chat_deployment=AOAI_DEPLOYMENT,
    embedding_deployment=AOAI_EMBEDDING_DEPLOYMENT,
    retrieval_index_rows=retrieval_index_rows,
    top_k=TOP_K_CONTEXT,
    temperature=TEMPERATURE,
)

print("LangGraph compiled successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC **run graph for each issue**

# COMMAND ----------

result_rows = []

for issue in issue_rows:
    state = {
        "workflow_name": WORKFLOW_NAME,
        "run_ts": RUN_TS,
        "sales_sk": issue.get("sales_sk"),
        "sales_id": issue.get("sales_id"),
        "issue_type": issue.get("issue_type"),
        "table_name": issue.get("table_name"),
        "severity": issue.get("severity"),
        "affected_records": issue.get("affected_records"),
        "retrieved_context_rows": [],
        "retrieved_context_count": 0,
        "retrieved_context_text": "",
        "recommendation": None,
        "validation_sql": None,
        "final_report": None,
        "orchestration_path": [],
        "generation_status": "PENDING",
        "generation_error": None,
    }

    final_state = graph.invoke(state)

    result_rows.append({
        "workflow_name": final_state.get("workflow_name"),
        "sales_sk": final_state.get("sales_sk"),
        "sales_id": final_state.get("sales_id"),
        "issue_type": final_state.get("issue_type"),
        "table_name": final_state.get("table_name"),
        "severity": final_state.get("severity"),
        "affected_records": final_state.get("affected_records"),
        "assigned_agent": final_state.get("assigned_agent"),
        "agent_focus": final_state.get("agent_focus"),
        "agent_note": final_state.get("agent_note"),
        "impact_score": final_state.get("impact_score"),
        "impact_label": final_state.get("impact_label"),
        "issue_summary": final_state.get("issue_summary"),
        "likely_root_cause": final_state.get("likely_root_cause"),
        "recommendation": final_state.get("recommendation"),
        "validation_sql": final_state.get("validation_sql"),
        "final_report": final_state.get("final_report"),
        "retrieved_context_count": final_state.get("retrieved_context_count"),
        "orchestration_path": " -> ".join(final_state.get("orchestration_path", [])),
        "_generation_status": final_state.get("generation_status"),
        "_generation_error": final_state.get("generation_error"),
        "_langgraph_run_ts": RUN_TS,
        "_langgraph_executed_at_utc": datetime.utcnow().isoformat(),
    })

print("LangGraph execution completed.")
print("Result rows:", len(result_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **create df_results**

# COMMAND ----------

result_schema = StructType([
    StructField("workflow_name", StringType(), True),
    StructField("sales_sk", LongType(), True),
    StructField("sales_id", StringType(), True),
    StructField("issue_type", StringType(), True),
    StructField("table_name", StringType(), True),
    StructField("severity", StringType(), True),
    StructField("affected_records", LongType(), True),
    StructField("assigned_agent", StringType(), True),
    StructField("agent_focus", StringType(), True),
    StructField("agent_note", StringType(), True),
    StructField("impact_score", DoubleType(), True),
    StructField("impact_label", StringType(), True),
    StructField("issue_summary", StringType(), True),
    StructField("likely_root_cause", StringType(), True),
    StructField("recommendation", StringType(), True),
    StructField("validation_sql", StringType(), True),
    StructField("final_report", StringType(), True),
    StructField("retrieved_context_count", IntegerType(), True),
    StructField("orchestration_path", StringType(), True),
    StructField("_generation_status", StringType(), True),
    StructField("_generation_error", StringType(), True),
    StructField("_langgraph_run_ts", StringType(), True),
    StructField("_langgraph_executed_at_utc", StringType(), True),
])

df_results = spark.createDataFrame(result_rows, schema=result_schema)
display(df_results.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **create df_summary**

# COMMAND ----------

df_summary = (
    df_results
    .groupBy("workflow_name", "_generation_status", "impact_label", "severity")
    .agg(
        F.count("*").alias("issue_count"),
        F.avg("retrieved_context_count").alias("avg_retrieved_context_count")
    )
    .withColumn("avg_retrieved_context_count", F.round(F.col("avg_retrieved_context_count"), 3))
    .withColumn("_summary_run_ts", F.lit(RUN_TS))
    .withColumn("_summary_created_at_utc", F.current_timestamp())
)

display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **write outputs**

# COMMAND ----------

(
    df_results.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)

(
    df_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SUMMARY_PATH)
)

register_external_delta_table(SUMMARY_TBL, SUMMARY_PATH)

print("LangGraph outputs written successfully.")
print(OUTPUT_TBL, "->", OUTPUT_PATH)
print(SUMMARY_TBL, "->", SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("langgraph_multi_agent_rag_results", spark.table(OUTPUT_TBL).count()),
    ("langgraph_multi_agent_rag_summary", spark.table(SUMMARY_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample output view**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .select(
             "workflow_name",
             "sales_id",
             "issue_type",
             "impact_label",
             "retrieved_context_count",
             "orchestration_path",
             "recommendation",
             "_generation_status"
         )
         .limit(30)
)