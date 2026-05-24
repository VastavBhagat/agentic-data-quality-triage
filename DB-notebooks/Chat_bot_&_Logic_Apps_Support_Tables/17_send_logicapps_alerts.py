# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 17_send_logicapps_alerts
# MAGIC **Purpose:**
# MAGIC Send grouped alert payloads to Azure Logic Apps only when READY alerts exist, and persist send audit/status outputs.

# COMMAND ----------

# MAGIC %md
# MAGIC **install requests and restart Python**

# COMMAND ----------

# MAGIC %pip install requests
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from datetime import datetime, date
import json
import uuid

import requests
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType, IntegerType
)

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
RUN_ID = str(uuid.uuid4())
LOAD_MODE = "overwrite"

PAYLOAD_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_payload"

SEND_LOG_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_send_log"
SENT_STATUS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_sent_status"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
SEND_LOG_PATH = f"{GOLD_BASE_PATH}/logicapps_alert_send_log"
SENT_STATUS_PATH = f"{GOLD_BASE_PATH}/logicapps_alert_sent_status"

# Store this URL in a Databricks secret before production/demo use.
LOGIC_APP_URL = dbutils.secrets.get("logicapps-scope", "logicapps-http-url")

REQUEST_TIMEOUT_SECONDS = 60

# COMMAND ----------

# MAGIC %md
# MAGIC **helper to register Delta tables**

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
# MAGIC **helper to convert payload values to JSON-safe format**

# COMMAND ----------

def make_json_safe(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: make_json_safe(v) for k, v in value.items()}
    return value

# COMMAND ----------

# MAGIC %md
# MAGIC **read payload table and filter READY alerts**

# COMMAND ----------

df_payload_all = spark.table(PAYLOAD_TBL)

# READY logic:
# If your payload table already only contains fresh alerts, this still works.
# If alert_status exists, filter READY only. Otherwise keep all rows.
payload_cols = set(df_payload_all.columns)

if "alert_status" in payload_cols:
    df_payload_ready = df_payload_all.filter(F.col("alert_status") == "READY")
else:
    df_payload_ready = df_payload_all

print("Total payload rows:", df_payload_all.count())
print("READY payload rows:", df_payload_ready.count())

display(df_payload_ready)

# COMMAND ----------

# MAGIC %md
# MAGIC **collect READY alerts and build request payload**

# COMMAND ----------

ready_rows_raw = [row.asDict(recursive=True) for row in df_payload_ready.collect()]
ready_rows = [make_json_safe(row) for row in ready_rows_raw]

payload = {"alerts": ready_rows}

ready_count = len(ready_rows)

print("RUN_ID:", RUN_ID)
print("READY alerts to send:", ready_count)

if ready_count > 0:
    print("Sample payload preview:")
    print(json.dumps({"alerts": ready_rows[:1]}, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC **send payload to Logic Apps**

# COMMAND ----------

response_status_code = None
response_text = None
send_status = "SKIPPED"
send_reason = None
sent_alert_count = 0

if ready_count == 0:
    send_status = "SKIPPED"
    send_reason = "No READY alerts found"
else:
    try:
        response = requests.post(
            LOGIC_APP_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS
        )
        response_status_code = response.status_code
        response_text = response.text

        if 200 <= response.status_code < 300:
            send_status = "SUCCESS"
            sent_alert_count = ready_count
            send_reason = "Alerts posted successfully to Logic Apps"
        else:
            send_status = "FAILED"
            send_reason = f"Non-success HTTP status: {response.status_code}"
    except Exception as e:
        send_status = "FAILED"
        response_text = str(e)
        send_reason = "Exception raised during Logic Apps POST"

print("send_status:", send_status)
print("response_status_code:", response_status_code)
print("send_reason:", send_reason)
print("sent_alert_count:", sent_alert_count)

# COMMAND ----------

# MAGIC %md
# MAGIC **build send log DataFrame**

# COMMAND ----------

send_log_rows = [
    (
        RUN_ID,
        RUN_TS,
        ready_count,
        sent_alert_count,
        send_status,
        str(response_status_code) if response_status_code is not None else None,
        response_text,
        send_reason,
        LOGIC_APP_URL[:120] if LOGIC_APP_URL else None,
    )
]

send_log_schema = StructType([
    StructField("run_id", StringType(), True),
    StructField("run_ts_utc", StringType(), True),
    StructField("ready_alert_count", LongType(), True),
    StructField("sent_alert_count", LongType(), True),
    StructField("send_status", StringType(), True),
    StructField("response_status_code", StringType(), True),
    StructField("response_text", StringType(), True),
    StructField("send_reason", StringType(), True),
    StructField("logic_app_url_prefix", StringType(), True),
])

df_send_log = (
    spark.createDataFrame(send_log_rows, schema=send_log_schema)
         .withColumn("_created_at_utc", F.current_timestamp())
)

display(df_send_log)

# COMMAND ----------

# MAGIC %md
# MAGIC **build sent-status DataFrame**

# COMMAND ----------

# Build sent-status rows only when send succeeds.
if send_status == "SUCCESS" and ready_count > 0:
    df_sent_status = (
        df_payload_ready
        .withColumn("send_run_id", F.lit(RUN_ID))
        .withColumn("send_run_ts_utc", F.lit(RUN_TS))
        .withColumn("send_status", F.lit("SENT"))
        .withColumn("send_reason", F.lit(send_reason))
        .withColumn("response_status_code", F.lit(str(response_status_code)))
        .withColumn("_sent_created_at_utc", F.current_timestamp())
    )
else:
    sent_status_schema = StructType([
        StructField("workflow_name", StringType(), True),
        StructField("issue_type", StringType(), True),
        StructField("table_name", StringType(), True),
        StructField("impact_label", StringType(), True),
        StructField("assigned_agent", StringType(), True),
        StructField("issue_count", LongType(), True),
        StructField("distinct_sales_id_count", LongType(), True),
        StructField("avg_impact_score", StringType(), True),
        StructField("max_impact_score", StringType(), True),
        StructField("avg_retrieved_context_count", StringType(), True),
        StructField("sample_sales_ids", StringType(), True),
        StructField("sample_severity", StringType(), True),
        StructField("sample_issue_summary", StringType(), True),
        StructField("sample_likely_root_cause", StringType(), True),
        StructField("sample_recommendation", StringType(), True),
        StructField("sample_validation_sql", StringType(), True),
        StructField("sample_final_report", StringType(), True),
        StructField("alert_priority", StringType(), True),
        StructField("alert_channel", StringType(), True),
        StructField("alert_status", StringType(), True),
        StructField("alert_title", StringType(), True),
        StructField("alert_message", StringType(), True),
        StructField("_alert_run_ts", StringType(), True),
        StructField("_alert_created_at_utc", StringType(), True),
        StructField("send_run_id", StringType(), True),
        StructField("send_run_ts_utc", StringType(), True),
        StructField("send_status", StringType(), True),
        StructField("send_reason", StringType(), True),
        StructField("response_status_code", StringType(), True),
        StructField("_sent_created_at_utc", StringType(), True),
    ])
    df_sent_status = spark.createDataFrame([], schema=sent_status_schema)

display(df_sent_status)

# COMMAND ----------

# MAGIC %md
# MAGIC **write send log table**

# COMMAND ----------

(
    df_send_log.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SEND_LOG_PATH)
)

register_external_delta_table(SEND_LOG_TBL, SEND_LOG_PATH)

print("Logic Apps send log written:")
print(SEND_LOG_TBL, "->", SEND_LOG_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write sent-status table**

# COMMAND ----------

(
    df_sent_status.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SENT_STATUS_PATH)
)

register_external_delta_table(SENT_STATUS_TBL, SENT_STATUS_PATH)

print("Logic Apps sent-status table written:")
print(SENT_STATUS_TBL, "->", SENT_STATUS_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("logicapps_alert_send_log", spark.table(SEND_LOG_TBL).count()),
    ("logicapps_alert_sent_status", spark.table(SENT_STATUS_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **display send log and sent-status outputs**

# COMMAND ----------

display(spark.table(SEND_LOG_TBL))
display(spark.table(SENT_STATUS_TBL))

# COMMAND ----------

print("17_send_logicapps_alerts completed.")
print("RUN_ID:", RUN_ID)
print("RUN_TS:", RUN_TS)
print("READY alerts found:", ready_count)
print("Alerts sent:", sent_alert_count)
print("Send status:", send_status)
print("Response status code:", response_status_code)