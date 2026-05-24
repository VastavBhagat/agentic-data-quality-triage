# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 16_logicapps_alert_support
# MAGIC **Purpose:**
# MAGIC Prepare Logic Apps-ready grouped alert tables from final LangGraph outputs.

# COMMAND ----------

from datetime import datetime

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

LANGGRAPH_RESULTS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.langgraph_multi_agent_rag_results"
PBI_ISSUE_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.powerbi_issue_summary"
STREAMLIT_WORKFLOW_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.streamlit_workflow_summary"

ALERT_QUEUE_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_queue"
ALERT_SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_summary"
ALERT_PAYLOAD_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_payload"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
ALERT_QUEUE_PATH = f"{GOLD_BASE_PATH}/logicapps_alert_queue"
ALERT_SUMMARY_PATH = f"{GOLD_BASE_PATH}/logicapps_alert_summary"
ALERT_PAYLOAD_PATH = f"{GOLD_BASE_PATH}/logicapps_alert_payload"

# COMMAND ----------

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

# COMMAND ----------

df_results = spark.table(LANGGRAPH_RESULTS_TBL)
df_issue_summary = spark.table(PBI_ISSUE_SUMMARY_TBL)
df_workflow_summary = spark.table(STREAMLIT_WORKFLOW_SUMMARY_TBL)

print("LangGraph result rows:", df_results.count())
print("Power BI issue summary rows:", df_issue_summary.count())
print("Streamlit workflow summary rows:", df_workflow_summary.count())

display(df_results.limit(10))
display(df_issue_summary)
display(df_workflow_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **grouped alert queue**

# COMMAND ----------

df_alert_queue = (
    df_results
    .filter(
        (F.col("_generation_status") == "SUCCESS") &
        (F.col("impact_label").isin("critical", "high"))
    )
    .groupBy(
        "workflow_name",
        "issue_type",
        "table_name",
        "impact_label",
        "assigned_agent"
    )
    .agg(
        F.count("*").alias("issue_count"),
        F.countDistinct("sales_id").alias("distinct_sales_id_count"),
        F.avg("impact_score").alias("avg_impact_score"),
        F.max("impact_score").alias("max_impact_score"),
        F.avg("retrieved_context_count").alias("avg_retrieved_context_count"),
        F.slice(F.array_sort(F.collect_set("sales_id")), 1, 5).alias("sample_sales_ids"),
        F.first("severity", ignorenulls=True).alias("sample_severity"),
        F.first("issue_summary", ignorenulls=True).alias("sample_issue_summary"),
        F.first("likely_root_cause", ignorenulls=True).alias("sample_likely_root_cause"),
        F.first("recommendation", ignorenulls=True).alias("sample_recommendation"),
        F.first("validation_sql", ignorenulls=True).alias("sample_validation_sql"),
        F.first("final_report", ignorenulls=True).alias("sample_final_report")
    )
    .withColumn("avg_impact_score", F.round(F.col("avg_impact_score"), 3))
    .withColumn("max_impact_score", F.round(F.col("max_impact_score"), 3))
    .withColumn("avg_retrieved_context_count", F.round(F.col("avg_retrieved_context_count"), 3))
    .withColumn(
        "alert_priority",
        F.when(F.col("impact_label").isin("critical", "high"), F.lit("P1"))
         .otherwise(F.lit("P2"))
    )
    .withColumn(
        "alert_channel",
        F.when(F.col("impact_label").isin("critical","high"), F.lit("email_and_teams"))
         .otherwise(F.lit("teams"))
    )
    .withColumn("alert_status", F.lit("READY"))
    .withColumn("_alert_run_ts", F.lit(RUN_TS))
    .withColumn("_alert_created_at_utc", F.current_timestamp())
    .orderBy(F.desc("max_impact_score"), F.desc("issue_count"), "issue_type")
)

display(df_alert_queue.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **alert summary**

# COMMAND ----------

selected_workflow = (
    df_workflow_summary
    .filter(F.col("selected_flag") == "selected")
    .select("workflow_name")
    .first()
)
selected_workflow_name = selected_workflow["workflow_name"] if selected_workflow else "unknown"

total_grouped_alerts = df_alert_queue.count()
p1_alerts = df_alert_queue.filter(F.col("alert_priority") == "P1").count()
p2_alerts = df_alert_queue.filter(F.col("alert_priority") == "P2").count()
teams_alerts = df_alert_queue.filter(F.col("alert_channel") == "teams").count()
email_teams_alerts = df_alert_queue.filter(F.col("alert_channel") == "email_and_teams").count()
total_underlying_issue_rows = df_alert_queue.select(F.sum("issue_count").alias("v")).first()["v"] or 0

summary_rows = [
    ("selected_workflow", selected_workflow_name),
    ("total_grouped_alerts", str(total_grouped_alerts)),
    ("total_underlying_issue_rows", str(total_underlying_issue_rows)),
    ("p1_alerts", str(p1_alerts)),
    ("p2_alerts", str(p2_alerts)),
    ("teams_alerts", str(teams_alerts)),
    ("email_and_teams_alerts", str(email_teams_alerts)),
]

summary_schema = StructType([
    StructField("metric_name", StringType(), True),
    StructField("metric_value", StringType(), True),
])

df_alert_summary = (
    spark.createDataFrame(summary_rows, schema=summary_schema)
         .withColumn("_alert_run_ts", F.lit(RUN_TS))
         .withColumn("_alert_created_at_utc", F.current_timestamp())
)

display(df_alert_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **grouped alert payload**

# COMMAND ----------

df_alert_payload = (
    df_alert_queue
    .select(
        "workflow_name",
        "issue_type",
        "table_name",
        "impact_label",
        "assigned_agent",
        "issue_count",
        "distinct_sales_id_count",
        "avg_impact_score",
        "max_impact_score",
        "avg_retrieved_context_count",
        "sample_sales_ids",
        "sample_severity",
        "sample_issue_summary",
        "sample_likely_root_cause",
        "sample_recommendation",
        "sample_validation_sql",
        "sample_final_report",
        "alert_priority",
        "alert_channel",
        "alert_status"
    )
    .withColumn(
        "alert_title",
        F.concat_ws(
            " - ",
            F.col("alert_priority"),
            F.col("impact_label"),
            F.col("issue_type")
        )
    )
    .withColumn(
        "alert_message",
        F.concat_ws(
            " | ",
            F.concat(F.lit("issue_type="), F.coalesce(F.col("issue_type"), F.lit(""))),
            F.concat(F.lit("table="), F.coalesce(F.col("table_name"), F.lit(""))),
            F.concat(F.lit("agent="), F.coalesce(F.col("assigned_agent"), F.lit(""))),
            F.concat(F.lit("issue_count="), F.col("issue_count").cast("string")),
            F.concat(F.lit("avg_impact_score="), F.col("avg_impact_score").cast("string")),
            F.concat(F.lit("sample_sales_ids="), F.concat_ws(",", F.col("sample_sales_ids"))),
            F.concat(F.lit("summary="), F.coalesce(F.col("sample_issue_summary"), F.lit(""))),
            F.concat(F.lit("recommendation="), F.coalesce(F.col("sample_recommendation"), F.lit("")))
        )
    )
    .withColumn("_alert_run_ts", F.lit(RUN_TS))
    .withColumn("_alert_created_at_utc", F.current_timestamp())
)

display(df_alert_payload.limit(20))

# COMMAND ----------

(
    df_alert_queue.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(ALERT_QUEUE_PATH)
)

register_external_delta_table(ALERT_QUEUE_TBL, ALERT_QUEUE_PATH)

print("Logic Apps alert queue written successfully:")
print(ALERT_QUEUE_TBL, "->", ALERT_QUEUE_PATH)

# COMMAND ----------

(
    df_alert_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(ALERT_SUMMARY_PATH)
)

register_external_delta_table(ALERT_SUMMARY_TBL, ALERT_SUMMARY_PATH)

print("Logic Apps alert summary written successfully:")
print(ALERT_SUMMARY_TBL, "->", ALERT_SUMMARY_PATH)

# COMMAND ----------

(
    df_alert_payload.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(ALERT_PAYLOAD_PATH)
)

register_external_delta_table(ALERT_PAYLOAD_TBL, ALERT_PAYLOAD_PATH)

print("Logic Apps alert payload written successfully:")
print(ALERT_PAYLOAD_TBL, "->", ALERT_PAYLOAD_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("logicapps_alert_queue", spark.table(ALERT_QUEUE_TBL).count()),
    ("logicapps_alert_summary", spark.table(ALERT_SUMMARY_TBL).count()),
    ("logicapps_alert_payload", spark.table(ALERT_PAYLOAD_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample grouped alert queue**

# COMMAND ----------

display(
    spark.table(ALERT_QUEUE_TBL)
         .select(
             "workflow_name",
             "issue_type",
             "table_name",
             "impact_label",
             "assigned_agent",
             "issue_count",
             "distinct_sales_id_count",
             "alert_priority",
             "alert_channel",
             "alert_status"
         )
         .limit(30)
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample grouped alert payload**

# COMMAND ----------

display(
    spark.table(ALERT_PAYLOAD_TBL)
         .select(
             "workflow_name",
             "issue_type",
             "issue_count",
             "alert_title",
             "alert_message"
         )
         .limit(20)
)