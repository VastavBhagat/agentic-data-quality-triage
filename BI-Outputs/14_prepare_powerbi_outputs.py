# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 14_prepare_powerbi_outputs
# MAGIC **Purpose:**
# MAGIC Prepare Power BI-ready tables for both:
# MAGIC 1. workflow comparison and selection
# MAGIC 2. production LangGraph issue operations
# MAGIC
# MAGIC **Inputs:**
# MAGIC dq_catalog.gold.workflow_comparison_summary,
# MAGIC dq_catalog.gold.workflow_selection_summary,
# MAGIC dq_catalog.gold.workflow_groundtruth_evaluation,
# MAGIC dq_catalog.gold.langgraph_multi_agent_rag_results,
# MAGIC dq_catalog.gold.langgraph_multi_agent_rag_summary
# MAGIC
# MAGIC **Outputs:**
# MAGIC dq_catalog.gold.powerbi_workflow_comparison_summary,
# MAGIC dq_catalog.gold.powerbi_workflow_selection_summary,
# MAGIC dq_catalog.gold.powerbi_workflow_groundtruth_summary,
# MAGIC dq_catalog.gold.powerbi_issue_detail,
# MAGIC dq_catalog.gold.powerbi_issue_summary,
# MAGIC dq_catalog.gold.powerbi_issue_type_summary,
# MAGIC dq_catalog.gold.powerbi_agent_summary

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

WORKFLOW_COMPARISON_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.workflow_comparison_summary"
WORKFLOW_SELECTION_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.workflow_selection_summary"
WORKFLOW_GT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.workflow_groundtruth_evaluation"

LANGGRAPH_RESULTS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.langgraph_multi_agent_rag_results"
LANGGRAPH_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.langgraph_multi_agent_rag_summary"

PBI_WORKFLOW_COMPARISON_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_workflow_comparison_summary"
PBI_WORKFLOW_SELECTION_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_workflow_selection_summary"
PBI_WORKFLOW_GT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_workflow_groundtruth_summary"

PBI_DETAIL_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_issue_detail"
PBI_ISSUE_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_issue_summary"
PBI_ISSUE_TYPE_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_issue_type_summary"
PBI_AGENT_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_agent_summary"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"

PBI_WORKFLOW_COMPARISON_PATH = f"{GOLD_BASE_PATH}/powerbi_workflow_comparison_summary"
PBI_WORKFLOW_SELECTION_PATH = f"{GOLD_BASE_PATH}/powerbi_workflow_selection_summary"
PBI_WORKFLOW_GT_PATH = f"{GOLD_BASE_PATH}/powerbi_workflow_groundtruth_summary"

PBI_DETAIL_PATH = f"{GOLD_BASE_PATH}/powerbi_issue_detail"
PBI_ISSUE_SUMMARY_PATH = f"{GOLD_BASE_PATH}/powerbi_issue_summary"
PBI_ISSUE_TYPE_SUMMARY_PATH = f"{GOLD_BASE_PATH}/powerbi_issue_type_summary"
PBI_AGENT_SUMMARY_PATH = f"{GOLD_BASE_PATH}/powerbi_agent_summary"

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

# COMMAND ----------

df_workflow_comparison = spark.table(WORKFLOW_COMPARISON_TBL)
df_workflow_selection = spark.table(WORKFLOW_SELECTION_TBL)
df_workflow_gt = spark.table(WORKFLOW_GT_TBL)

df_langgraph_results = spark.table(LANGGRAPH_RESULTS_TBL)
df_langgraph_summary = spark.table(LANGGRAPH_SUMMARY_TBL)

print("Workflow comparison rows:", df_workflow_comparison.count())
print("Workflow selection rows:", df_workflow_selection.count())
print("Workflow ground-truth rows:", df_workflow_gt.count())
print("LangGraph result rows:", df_langgraph_results.count())
print("LangGraph summary rows:", df_langgraph_summary.count())

display(df_workflow_comparison)
display(df_workflow_selection)
display(df_workflow_gt)
display(df_langgraph_results.limit(10))
display(df_langgraph_summary.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **Power BI workflow comparison summary**

# COMMAND ----------

df_pbi_workflow_comparison = (
    df_workflow_comparison
    .select(
        "workflow_name",
        "total_issue_rows",
        "successful_generation_rows",
        "high_priority_rows",
        "medium_or_low_priority_rows",
        "distinct_issue_types",
        "avg_final_report_length",
        "avg_validation_sql_length",
        "avg_retrieved_context_count",
        "generation_success_rate"
    )
    .withColumn("_powerbi_run_ts", F.lit(RUN_TS))
    .withColumn("_powerbi_created_at_utc", F.current_timestamp())
)

display(df_pbi_workflow_comparison)

# COMMAND ----------

# MAGIC %md
# MAGIC **Power BI workflow selection summary**

# COMMAND ----------

df_pbi_workflow_selection = (
    df_workflow_selection
    .select(
        "workflow_name",
        "ground_truth_recall",
        "top10_hit_rate",
        "detection_coverage_score",
        "prioritization_score",
        "explanation_quality_score",
        "groundedness_score",
        "operational_efficiency_score",
        "engineer_usability_score",
        "final_weighted_score",
        "is_selected_for_langgraph",
        "selection_reason"
    )
    .withColumn(
        "selected_flag",
        F.when(F.col("is_selected_for_langgraph") == True, F.lit("selected")).otherwise(F.lit("not_selected"))
    )
    .withColumn("_powerbi_run_ts", F.lit(RUN_TS))
    .withColumn("_powerbi_created_at_utc", F.current_timestamp())
)

display(df_pbi_workflow_selection)

# COMMAND ----------

# MAGIC %md
# MAGIC **Power BI workflow ground-truth summary**

# COMMAND ----------

df_pbi_workflow_gt = (
    df_workflow_gt
    .select(
        "workflow_name",
        "matched_ground_truth_rows",
        "total_ground_truth_rows",
        "ground_truth_recall",
        "best_top_k_hit_rate"
    )
    .withColumn("_powerbi_run_ts", F.lit(RUN_TS))
    .withColumn("_powerbi_created_at_utc", F.current_timestamp())
)

display(df_pbi_workflow_gt)

# COMMAND ----------

# MAGIC %md
# MAGIC **Power BI detail table**

# COMMAND ----------

df_pbi_detail = (
    df_langgraph_results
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
    .withColumn("has_retrieved_context", F.when(F.col("retrieved_context_count") > 0, F.lit("yes")).otherwise(F.lit("no")))
    .withColumn("has_validation_sql", F.when(F.col("validation_sql").isNotNull(), F.lit("yes")).otherwise(F.lit("no")))
    .withColumn("has_final_report", F.when(F.col("final_report").isNotNull(), F.lit("yes")).otherwise(F.lit("no")))
    .withColumn("_powerbi_run_ts", F.lit(RUN_TS))
    .withColumn("_powerbi_created_at_utc", F.current_timestamp())
)

display(df_pbi_detail.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **Power BI issue summary cards**

# COMMAND ----------

total_rows = df_langgraph_results.count()
success_rows = df_langgraph_results.filter(F.col("_generation_status") == "SUCCESS").count()
failed_rows = df_langgraph_results.filter(F.col("_generation_status") == "FAILED").count()
critical_rows = df_langgraph_results.filter(F.col("impact_label") == "critical").count()
high_rows = df_langgraph_results.filter(F.col("impact_label") == "high").count()
medium_rows = df_langgraph_results.filter(F.col("impact_label") == "medium").count()
low_rows = df_langgraph_results.filter(F.col("impact_label") == "low").count()
avg_impact_score = df_langgraph_results.select(F.avg("impact_score").alias("v")).first()["v"] or 0
avg_context_count = df_langgraph_results.select(F.avg("retrieved_context_count").alias("v")).first()["v"] or 0

summary_rows = [
    ("total_issue_rows", str(total_rows)),
    ("successful_rows", str(success_rows)),
    ("failed_rows", str(failed_rows)),
    ("critical_issue_rows", str(critical_rows)),
    ("high_issue_rows", str(high_rows)),
    ("medium_issue_rows", str(medium_rows)),
    ("low_issue_rows", str(low_rows)),
    ("avg_impact_score", str(round(float(avg_impact_score), 3))),
    ("avg_retrieved_context_count", str(round(float(avg_context_count), 3))),
]

summary_schema = StructType([
    StructField("metric_name", StringType(), True),
    StructField("metric_value", StringType(), True),
])

df_pbi_issue_summary = (
    spark.createDataFrame(summary_rows, schema=summary_schema)
         .withColumn("_powerbi_run_ts", F.lit(RUN_TS))
         .withColumn("_powerbi_created_at_utc", F.current_timestamp())
)

display(df_pbi_issue_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **Power BI issue type summary**

# COMMAND ----------

df_pbi_issue_type_summary = (
    df_langgraph_results
    .groupBy("issue_type")
    .agg(
        F.count("*").alias("issue_count"),
        F.avg("impact_score").alias("avg_impact_score"),
        F.avg("retrieved_context_count").alias("avg_retrieved_context_count"),
        F.sum(F.when(F.col("_generation_status") == "SUCCESS", 1).otherwise(0)).alias("success_count")
    )
    .withColumn("avg_impact_score", F.round(F.col("avg_impact_score"), 3))
    .withColumn("avg_retrieved_context_count", F.round(F.col("avg_retrieved_context_count"), 3))
    .withColumn("_powerbi_run_ts", F.lit(RUN_TS))
    .withColumn("_powerbi_created_at_utc", F.current_timestamp())
    .orderBy(F.desc("issue_count"), "issue_type")
)

display(df_pbi_issue_type_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **Power BI agent summary**

# COMMAND ----------

df_pbi_agent_summary = (
    df_langgraph_results
    .groupBy("assigned_agent", "agent_focus")
    .agg(
        F.count("*").alias("issue_count"),
        F.avg("impact_score").alias("avg_impact_score"),
        F.avg("retrieved_context_count").alias("avg_retrieved_context_count")
    )
    .withColumn("avg_impact_score", F.round(F.col("avg_impact_score"), 3))
    .withColumn("avg_retrieved_context_count", F.round(F.col("avg_retrieved_context_count"), 3))
    .withColumn("_powerbi_run_ts", F.lit(RUN_TS))
    .withColumn("_powerbi_created_at_utc", F.current_timestamp())
    .orderBy(F.desc("issue_count"), "assigned_agent")
)

display(df_pbi_agent_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **write workflow comparison summary**

# COMMAND ----------

(
    df_pbi_workflow_comparison.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(PBI_WORKFLOW_COMPARISON_PATH)
)

register_external_delta_table(PBI_WORKFLOW_COMPARISON_TBL, PBI_WORKFLOW_COMPARISON_PATH)

print("Power BI workflow comparison summary written successfully:")
print(PBI_WORKFLOW_COMPARISON_TBL, "->", PBI_WORKFLOW_COMPARISON_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write workflow selection summary**

# COMMAND ----------

(
    df_pbi_workflow_selection.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(PBI_WORKFLOW_SELECTION_PATH)
)

register_external_delta_table(PBI_WORKFLOW_SELECTION_TBL, PBI_WORKFLOW_SELECTION_PATH)

print("Power BI workflow selection summary written successfully:")
print(PBI_WORKFLOW_SELECTION_TBL, "->", PBI_WORKFLOW_SELECTION_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write workflow ground-truth summary**

# COMMAND ----------

(
    df_pbi_workflow_gt.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(PBI_WORKFLOW_GT_PATH)
)

register_external_delta_table(PBI_WORKFLOW_GT_TBL, PBI_WORKFLOW_GT_PATH)

print("Power BI workflow ground-truth summary written successfully:")
print(PBI_WORKFLOW_GT_TBL, "->", PBI_WORKFLOW_GT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write detail**

# COMMAND ----------

(
    df_pbi_detail.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(PBI_DETAIL_PATH)
)

register_external_delta_table(PBI_DETAIL_TBL, PBI_DETAIL_PATH)

print("Power BI detail table written successfully:")
print(PBI_DETAIL_TBL, "->", PBI_DETAIL_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write issue summary**

# COMMAND ----------

(
    df_pbi_issue_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(PBI_ISSUE_SUMMARY_PATH)
)

register_external_delta_table(PBI_ISSUE_SUMMARY_TBL, PBI_ISSUE_SUMMARY_PATH)

print("Power BI issue summary table written successfully:")
print(PBI_ISSUE_SUMMARY_TBL, "->", PBI_ISSUE_SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write issue type summary**

# COMMAND ----------

(
    df_pbi_issue_type_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(PBI_ISSUE_TYPE_SUMMARY_PATH)
)

register_external_delta_table(PBI_ISSUE_TYPE_SUMMARY_TBL, PBI_ISSUE_TYPE_SUMMARY_PATH)

print("Power BI issue type summary table written successfully:")
print(PBI_ISSUE_TYPE_SUMMARY_TBL, "->", PBI_ISSUE_TYPE_SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write agent summary**

# COMMAND ----------

(
    df_pbi_agent_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(PBI_AGENT_SUMMARY_PATH)
)

register_external_delta_table(PBI_AGENT_SUMMARY_TBL, PBI_AGENT_SUMMARY_PATH)

print("Power BI agent summary table written successfully:")
print(PBI_AGENT_SUMMARY_TBL, "->", PBI_AGENT_SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("powerbi_workflow_comparison_summary", spark.table(PBI_WORKFLOW_COMPARISON_TBL).count()),
    ("powerbi_workflow_selection_summary", spark.table(PBI_WORKFLOW_SELECTION_TBL).count()),
    ("powerbi_workflow_groundtruth_summary", spark.table(PBI_WORKFLOW_GT_TBL).count()),
    ("powerbi_issue_detail", spark.table(PBI_DETAIL_TBL).count()),
    ("powerbi_issue_summary", spark.table(PBI_ISSUE_SUMMARY_TBL).count()),
    ("powerbi_issue_type_summary", spark.table(PBI_ISSUE_TYPE_SUMMARY_TBL).count()),
    ("powerbi_agent_summary", spark.table(PBI_AGENT_SUMMARY_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample workflow comparison output**

# COMMAND ----------

display(
    spark.table(PBI_WORKFLOW_SELECTION_TBL)
         .select(
             "workflow_name",
             "ground_truth_recall",
             "top10_hit_rate",
             "final_weighted_score",
             "selected_flag"
         )
         .orderBy(F.desc("final_weighted_score"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample issue detail output**

# COMMAND ----------

display(
    spark.table(PBI_DETAIL_TBL)
         .select(
             "workflow_name",
             "sales_id",
             "issue_type",
             "severity",
             "impact_label",
             "assigned_agent",
             "has_retrieved_context",
             "has_validation_sql",
             "has_final_report"
         )
         .limit(30)
)