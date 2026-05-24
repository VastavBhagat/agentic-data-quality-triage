# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 15_streamlit_chatbot_support
# MAGIC **Purpose:**
# MAGIC Prepare Streamlit-ready chatbot support tables

# COMMAND ----------

# MAGIC %md
# MAGIC **import**

# COMMAND ----------

from datetime import datetime

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

PBI_WORKFLOW_COMPARISON_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_workflow_comparison_summary"
PBI_WORKFLOW_SELECTION_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_workflow_selection_summary"
PBI_WORKFLOW_GT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_workflow_groundtruth_summary"

PBI_DETAIL_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_issue_detail"
PBI_ISSUE_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_issue_summary"
PBI_ISSUE_TYPE_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_issue_type_summary"
PBI_AGENT_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_agent_summary"

STREAMLIT_ISSUE_SEARCH_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.streamlit_issue_search"
STREAMLIT_ISSUE_DETAIL_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.streamlit_issue_detail"
STREAMLIT_WORKFLOW_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.streamlit_workflow_summary"
STREAMLIT_CHAT_CONTEXT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.streamlit_chat_context"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
STREAMLIT_ISSUE_SEARCH_PATH = f"{GOLD_BASE_PATH}/streamlit_issue_search"
STREAMLIT_ISSUE_DETAIL_PATH = f"{GOLD_BASE_PATH}/streamlit_issue_detail"
STREAMLIT_WORKFLOW_SUMMARY_PATH = f"{GOLD_BASE_PATH}/streamlit_workflow_summary"
STREAMLIT_CHAT_CONTEXT_PATH = f"{GOLD_BASE_PATH}/streamlit_chat_context"

# COMMAND ----------

# MAGIC %md
# MAGIC **helpers**

# COMMAND ----------

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

# COMMAND ----------

df_workflow_comparison = spark.table(PBI_WORKFLOW_COMPARISON_TBL)
df_workflow_selection = spark.table(PBI_WORKFLOW_SELECTION_TBL)
df_workflow_gt = spark.table(PBI_WORKFLOW_GT_TBL)

df_issue_detail = spark.table(PBI_DETAIL_TBL)
df_issue_summary = spark.table(PBI_ISSUE_SUMMARY_TBL)
df_issue_type_summary = spark.table(PBI_ISSUE_TYPE_SUMMARY_TBL)
df_agent_summary = spark.table(PBI_AGENT_SUMMARY_TBL)

print("Power BI workflow comparison rows:", df_workflow_comparison.count())
print("Power BI workflow selection rows:", df_workflow_selection.count())
print("Power BI workflow GT rows:", df_workflow_gt.count())
print("Power BI issue detail rows:", df_issue_detail.count())
print("Power BI issue summary rows:", df_issue_summary.count())
print("Power BI issue type summary rows:", df_issue_type_summary.count())
print("Power BI agent summary rows:", df_agent_summary.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **issue search table**

# COMMAND ----------

df_streamlit_issue_search = (
    df_issue_detail
    .select(
        "workflow_name",
        "sales_id",
        "issue_type",
        "table_name",
        "severity",
        "impact_label",
        "assigned_agent",
        "has_retrieved_context",
        "has_validation_sql",
        "has_final_report"
    )
    .withColumn(
        "search_text",
        F.concat_ws(
            " | ",
            F.coalesce(F.col("sales_id"), F.lit("")),
            F.coalesce(F.col("issue_type"), F.lit("")),
            F.coalesce(F.col("table_name"), F.lit("")),
            F.coalesce(F.col("severity"), F.lit("")),
            F.coalesce(F.col("impact_label"), F.lit("")),
            F.coalesce(F.col("assigned_agent"), F.lit(""))
        )
    )
    .withColumn("_streamlit_run_ts", F.lit(RUN_TS))
    .withColumn("_streamlit_created_at_utc", F.current_timestamp())
)

display(df_streamlit_issue_search.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **issue detail table**

# COMMAND ----------

df_streamlit_issue_detail = (
    df_issue_detail
    .select(
        "workflow_name",
        "sales_sk",
        "sales_id",
        "issue_type",
        "table_name",
        "severity",
        "affected_records",
        "assigned_agent",
        "agent_focus",
        "impact_score",
        "impact_label",
        "issue_summary",
        "likely_root_cause",
        "recommendation",
        "validation_sql",
        "final_report",
        "retrieved_context_count",
        "orchestration_path",
        "_generation_status"
    )
    .withColumn("_streamlit_run_ts", F.lit(RUN_TS))
    .withColumn("_streamlit_created_at_utc", F.current_timestamp())
)

display(df_streamlit_issue_detail.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **workflow summary table**

# COMMAND ----------

df_streamlit_workflow_summary = (
    df_workflow_selection.alias("sel")
    .join(
        df_workflow_comparison.alias("cmp"),
        on="workflow_name",
        how="left"
    )
    .join(
        df_workflow_gt.alias("gt"),
        on="workflow_name",
        how="left"
    )
    .select(
        F.col("sel.workflow_name").alias("workflow_name"),
        F.col("sel.selected_flag").alias("selected_flag"),
        F.col("sel.selection_reason").alias("selection_reason"),
        F.col("sel.ground_truth_recall").alias("ground_truth_recall"),
        F.col("sel.top10_hit_rate").alias("top10_hit_rate"),
        F.col("sel.final_weighted_score").alias("final_weighted_score"),
        F.col("cmp.total_issue_rows").alias("total_issue_rows"),
        F.col("cmp.successful_generation_rows").alias("successful_generation_rows"),
        F.col("cmp.distinct_issue_types").alias("distinct_issue_types"),
        F.col("cmp.avg_retrieved_context_count").alias("avg_retrieved_context_count"),
        F.col("cmp.generation_success_rate").alias("generation_success_rate"),
        F.col("gt.matched_ground_truth_rows").alias("matched_ground_truth_rows"),
        F.col("gt.total_ground_truth_rows").alias("total_ground_truth_rows"),
        F.col("gt.best_top_k_hit_rate").alias("best_top_k_hit_rate")
    )
    .withColumn("_streamlit_run_ts", F.lit(RUN_TS))
    .withColumn("_streamlit_created_at_utc", F.current_timestamp())
)

display(df_streamlit_workflow_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **chat context table**

# COMMAND ----------

issue_summary_text = (
    df_issue_summary
    .select(
        F.concat_ws(": ", F.col("metric_name"), F.col("metric_value")).alias("line")
    )
    .agg(F.collect_list("line").alias("lines"))
    .first()["lines"]
)

issue_type_summary_text = (
    df_issue_type_summary
    .select(
        F.concat_ws(
            " | ",
            F.col("issue_type"),
            F.concat(F.lit("issue_count="), F.col("issue_count").cast("string")),
            F.concat(F.lit("avg_impact_score="), F.col("avg_impact_score").cast("string"))
        ).alias("line")
    )
    .agg(F.collect_list("line").alias("lines"))
    .first()["lines"]
)

agent_summary_text = (
    df_agent_summary
    .select(
        F.concat_ws(
            " | ",
            F.col("assigned_agent"),
            F.col("agent_focus"),
            F.concat(F.lit("issue_count="), F.col("issue_count").cast("string"))
        ).alias("line")
    )
    .agg(F.collect_list("line").alias("lines"))
    .first()["lines"]
)

workflow_summary_text = (
    df_streamlit_workflow_summary
    .select(
        F.concat_ws(
            " | ",
            F.col("workflow_name"),
            F.concat(F.lit("selected_flag="), F.col("selected_flag")),
            F.concat(F.lit("ground_truth_recall="), F.col("ground_truth_recall").cast("string")),
            F.concat(F.lit("final_weighted_score="), F.col("final_weighted_score").cast("string"))
        ).alias("line")
    )
    .agg(F.collect_list("line").alias("lines"))
    .first()["lines"]
)

chat_rows = [
    ("issue_summary_metrics", "\n".join(issue_summary_text or [])),
    ("issue_type_summary", "\n".join(issue_type_summary_text or [])),
    ("agent_summary", "\n".join(agent_summary_text or [])),
    ("workflow_summary", "\n".join(workflow_summary_text or [])),
]

chat_schema = StructType([
    StructField("context_type", StringType(), True),
    StructField("context_text", StringType(), True),
])

df_streamlit_chat_context = (
    spark.createDataFrame(chat_rows, schema=chat_schema)
         .withColumn("_streamlit_run_ts", F.lit(RUN_TS))
         .withColumn("_streamlit_created_at_utc", F.current_timestamp())
)

display(df_streamlit_chat_context)

# COMMAND ----------

# MAGIC %md
# MAGIC **write issue search**

# COMMAND ----------

(
    df_streamlit_issue_search.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(STREAMLIT_ISSUE_SEARCH_PATH)
)

register_external_delta_table(STREAMLIT_ISSUE_SEARCH_TBL, STREAMLIT_ISSUE_SEARCH_PATH)

print("Streamlit issue search table written successfully:")
print(STREAMLIT_ISSUE_SEARCH_TBL, "->", STREAMLIT_ISSUE_SEARCH_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write issue detail**

# COMMAND ----------

(
    df_streamlit_issue_detail.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(STREAMLIT_ISSUE_DETAIL_PATH)
)

register_external_delta_table(STREAMLIT_ISSUE_DETAIL_TBL, STREAMLIT_ISSUE_DETAIL_PATH)

print("Streamlit issue detail table written successfully:")
print(STREAMLIT_ISSUE_DETAIL_TBL, "->", STREAMLIT_ISSUE_DETAIL_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write workflow summary**

# COMMAND ----------

(
    df_streamlit_workflow_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(STREAMLIT_WORKFLOW_SUMMARY_PATH)
)

register_external_delta_table(STREAMLIT_WORKFLOW_SUMMARY_TBL, STREAMLIT_WORKFLOW_SUMMARY_PATH)

print("Streamlit workflow summary table written successfully:")
print(STREAMLIT_WORKFLOW_SUMMARY_TBL, "->", STREAMLIT_WORKFLOW_SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write chat context**

# COMMAND ----------

(
    df_streamlit_chat_context.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(STREAMLIT_CHAT_CONTEXT_PATH)
)

register_external_delta_table(STREAMLIT_CHAT_CONTEXT_TBL, STREAMLIT_CHAT_CONTEXT_PATH)

print("Streamlit chat context table written successfully:")
print(STREAMLIT_CHAT_CONTEXT_TBL, "->", STREAMLIT_CHAT_CONTEXT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("streamlit_issue_search", spark.table(STREAMLIT_ISSUE_SEARCH_TBL).count()),
    ("streamlit_issue_detail", spark.table(STREAMLIT_ISSUE_DETAIL_TBL).count()),
    ("streamlit_workflow_summary", spark.table(STREAMLIT_WORKFLOW_SUMMARY_TBL).count()),
    ("streamlit_chat_context", spark.table(STREAMLIT_CHAT_CONTEXT_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample chatbot-ready issue rows**

# COMMAND ----------

display(
    spark.table(STREAMLIT_ISSUE_SEARCH_TBL)
         .select(
             "workflow_name",
             "sales_id",
             "issue_type",
             "severity",
             "impact_label",
             "assigned_agent",
             "search_text"
         )
         .limit(30)
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample workflow summary rows**

# COMMAND ----------

display(
    spark.table(STREAMLIT_WORKFLOW_SUMMARY_TBL)
         .orderBy(F.desc("final_weighted_score"))
)