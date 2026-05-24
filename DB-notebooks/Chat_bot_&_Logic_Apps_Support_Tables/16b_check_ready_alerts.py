# Databricks notebook source
# Databricks notebook source
# Notebook: 16b_check_ready_alerts

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"
PAYLOAD_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.logicapps_alert_payload"

df_payload = spark.table(PAYLOAD_TBL)

if "alert_status" in df_payload.columns:
    ready_count = df_payload.filter("alert_status = 'READY'").count()
else:
    ready_count = df_payload.count()

should_send_alerts = ready_count > 0

print(f"READY alert count: {ready_count}")
print(f"should_send_alerts: {should_send_alerts}")

dbutils.jobs.taskValues.set(key="ready_alert_count", value=str(ready_count))
dbutils.jobs.taskValues.set(key="should_send_alerts", value=str(should_send_alerts).lower())

dbutils.notebook.exit(str(ready_count))