# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 17b_mark_logicapps_alerts_sent
# MAGIC **Purpose:**
# MAGIC Mark successfully sent Logic Apps alerts as SENT in the main payload table.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from datetime import datetime

from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()

PAYLOAD_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_payload"
SENT_STATUS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_sent_status"

# COMMAND ----------

# MAGIC %md
# MAGIC **read source tables**

# COMMAND ----------

df_payload = spark.table(PAYLOAD_TBL)
df_sent = spark.table(SENT_STATUS_TBL)

print("Payload rows:", df_payload.count())
print("Sent-status rows:", df_sent.count())

display(df_payload)
display(df_sent)

# COMMAND ----------

# MAGIC %md
# MAGIC **keep only successfully sent rows**

# COMMAND ----------

df_sent_success = (
    df_sent
    .filter(F.col("send_status") == "SENT")
    .select(
        "workflow_name",
        "issue_type",
        "table_name",
        "impact_label",
        "assigned_agent",
        "alert_title",
        "send_run_id",
        "send_run_ts_utc",
        "send_status",
        "send_reason",
        "response_status_code"
    )
    .dropDuplicates()
)

print("Successfully sent rows:", df_sent_success.count())
display(df_sent_success)

# COMMAND ----------

# MAGIC %md
# MAGIC **build updated payload table**

# COMMAND ----------

join_keys = [
    "workflow_name",
    "issue_type",
    "table_name",
    "impact_label",
    "assigned_agent",
    "alert_title",
]

df_payload_updated = (
    df_payload.alias("p")
    .join(
        df_sent_success.alias("s"),
        on=join_keys,
        how="left"
    )
    .withColumn(
        "alert_status",
        F.when(F.col("s.send_status") == "SENT", F.lit("SENT"))
         .otherwise(F.col("p.alert_status"))
    )
    .withColumn(
        "alert_sent_flag",
        F.when(F.col("s.send_status") == "SENT", F.lit(True))
         .otherwise(F.lit(False))
    )
    .withColumn(
        "alert_sent_run_id",
        F.col("s.send_run_id")
    )
    .withColumn(
        "alert_sent_at_utc",
        F.col("s.send_run_ts_utc")
    )
    .withColumn(
        "alert_sent_reason",
        F.col("s.send_reason")
    )
    .withColumn(
        "alert_response_status_code",
        F.col("s.response_status_code")
    )
    .select(
        "p.workflow_name",
        "p.issue_type",
        "p.table_name",
        "p.impact_label",
        "p.assigned_agent",
        "p.issue_count",
        "p.distinct_sales_id_count",
        "p.avg_impact_score",
        "p.max_impact_score",
        "p.avg_retrieved_context_count",
        "p.sample_sales_ids",
        "p.sample_severity",
        "p.sample_issue_summary",
        "p.sample_likely_root_cause",
        "p.sample_recommendation",
        "p.sample_validation_sql",
        "p.sample_final_report",
        "p.alert_priority",
        "p.alert_channel",
        "alert_status",
        "p.alert_title",
        "p.alert_message",
        "p._alert_run_ts",
        "p._alert_created_at_utc",
        "alert_sent_flag",
        "alert_sent_run_id",
        "alert_sent_at_utc",
        "alert_sent_reason",
        "alert_response_status_code"
    )
)

display(df_payload_updated)

# COMMAND ----------

# MAGIC %md
# MAGIC **overwrite payload table in place**

# COMMAND ----------

(
    df_payload_updated.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(PAYLOAD_TBL)
)

print("Updated payload table written successfully.")
print(PAYLOAD_TBL)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation**

# COMMAND ----------

df_validation = spark.table(PAYLOAD_TBL)

display(
    df_validation
    .groupBy("alert_status", "alert_sent_flag", "alert_response_status_code")
    .count()
)

# COMMAND ----------

# MAGIC %md
# MAGIC **final run summary**

# COMMAND ----------

print("17b_mark_logicapps_alerts_sent completed.")
print("Run timestamp (UTC):", RUN_TS)
print("Payload table updated with SENT status.")