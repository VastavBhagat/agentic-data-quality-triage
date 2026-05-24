# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 05a_run_detection_agents
# MAGIC **Purpose:**
# MAGIC Classify baseline-detected issues into analytical handling groups and create reviewed outputs for downstream agent workflows.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType
from datetime import datetime

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

INPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.issues_detected"

REVIEWED_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.detection_agents_reviewed"
SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.detection_agent_summary"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
REVIEWED_PATH = f"{GOLD_BASE_PATH}/detection_agents_reviewed"
SUMMARY_PATH = f"{GOLD_BASE_PATH}/detection_agent_summary"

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

# MAGIC %md
# MAGIC **read baseline issue output**

# COMMAND ----------

df_issues = spark.table(INPUT_TBL)

print("Detected issue rows:", df_issues.count())
display(df_issues.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **define routing groups**

# COMMAND ----------

data_quality_issue_types = [
    "duplicate_transaction_detected",
    "missing_dimension_reference_detected",
    "missing_business_attribute_detected",
    "business_rule_violation_detected"
]

drift_issue_types = [
    "gradual_quality_degradation_detected"
]

anomaly_issue_types = [
    "transaction_volume_anomaly_detected",
    "revenue_anomaly_detected",
    "timestamp_date_issue_detected",
    "join_explosion_indicator_detected"
]

# COMMAND ----------

# MAGIC %md
# MAGIC **assign agent group**

# COMMAND ----------

df_detection_agents = (
    df_issues
    .withColumn(
        "assigned_agent",
        F.when(F.col("issue_type").isin(data_quality_issue_types), F.lit("data_quality_check_agent"))
         .when(F.col("issue_type").isin(drift_issue_types), F.lit("drift_detection_agent"))
         .when(F.col("issue_type").isin(anomaly_issue_types), F.lit("anomaly_detection_agent"))
         .otherwise(F.lit("unclassified_agent"))
    )
    .withColumn(
        "agent_focus",
        F.when(F.col("assigned_agent") == "data_quality_check_agent", F.lit("structured data quality findings"))
         .when(F.col("assigned_agent") == "drift_detection_agent", F.lit("distribution and reporting degradation"))
         .when(F.col("assigned_agent") == "anomaly_detection_agent", F.lit("business metric and anomaly findings"))
         .otherwise(F.lit("unclassified"))
    )
)

display(df_detection_agents.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **add agent interpretation note**

# COMMAND ----------

df_detection_agents_reviewed = (
    df_detection_agents
    .withColumn(
        "agent_note",
        F.when(
            F.col("assigned_agent") == "data_quality_check_agent",
            F.lit("This issue belongs to structured data quality validation such as duplicates, missing references, missing attributes, or invalid rule-based values.")
        )
        .when(
            F.col("assigned_agent") == "drift_detection_agent",
            F.lit("This issue belongs to drift or progressive degradation analysis and likely reflects abnormal change in reporting behavior over time.")
        )
        .when(
            F.col("assigned_agent") == "anomaly_detection_agent",
            F.lit("This issue belongs to anomaly analysis and likely affects business-facing metrics such as transaction volume, revenue, date behavior, or row explosion.")
        )
        .otherwise(
            F.lit("This issue could not be classified into a known analytical handling group.")
        )
    )
    .withColumn("_reviewed_at_utc", F.current_timestamp())
    .withColumn("_review_run_ts", F.lit(RUN_TS))
)

display(df_detection_agents_reviewed.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **create grouped summary**

# COMMAND ----------

df_detection_agent_summary = (
    df_detection_agents_reviewed
    .groupBy("assigned_agent", "agent_focus", "severity")
    .agg(
        F.count("*").alias("issue_count"),
        F.sum("affected_records").alias("total_affected_records")
    )
    .orderBy("assigned_agent", "severity")
    .withColumn("_summary_created_at_utc", F.current_timestamp())
    .withColumn("_summary_run_ts", F.lit(RUN_TS))
)

display(df_detection_agent_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **write reviewed output**

# COMMAND ----------

(
    df_detection_agents_reviewed.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(REVIEWED_PATH)
)

register_external_delta_table(REVIEWED_TBL, REVIEWED_PATH)

print("Reviewed detection output written successfully:")
print(REVIEWED_TBL, "->", REVIEWED_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write summary output**

# COMMAND ----------

(
    df_detection_agent_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SUMMARY_PATH)
)

register_external_delta_table(SUMMARY_TBL, SUMMARY_PATH)

print("Detection agent summary written successfully:")
print(SUMMARY_TBL, "->", SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

summary_rows = [
    ("detection_agents_reviewed", spark.table(REVIEWED_TBL).count()),
    ("detection_agent_summary", spark.table(SUMMARY_TBL).count()),
]

summary_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation_summary = spark.createDataFrame(summary_rows, schema=summary_schema)
display(df_validation_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **counts by assigned agent**

# COMMAND ----------

display(
    spark.table(REVIEWED_TBL)
         .groupBy("assigned_agent", "agent_focus", "severity")
         .count()
         .orderBy("assigned_agent", "severity")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample reviewed output**

# COMMAND ----------

display(
    spark.table(REVIEWED_TBL)
         .select(
             "sales_sk",
             "sales_id",
             "issue_type",
             "table_name",
             "severity",
             "affected_records",
             "assigned_agent",
             "agent_focus",
             "agent_note",
             "_reviewed_at_utc",
             "_review_run_ts"
         )
         .limit(25)
)