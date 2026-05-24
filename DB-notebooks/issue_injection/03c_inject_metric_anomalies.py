# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 03c_inject_metric_anomalies
# MAGIC **Purpose:**
# MAGIC Inject realistic metric and time-based anomalies into Gold working tables and create ground-truth issue records for evaluation.
# MAGIC
# MAGIC **Issue types:**
# MAGIC 1. transaction_volume_anomaly
# MAGIC 2. revenue_anomaly
# MAGIC 3. partial_batch_load
# MAGIC 4. timestamp_date_parsing_issue
# MAGIC 5. gradual_data_quality_degradation
# MAGIC 6. one_to_many_join_explosion

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import Window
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

# Inputs
INPUT_NORM_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_normalized_injected"
INPUT_DENORM_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_denormalized_promo_injected"

# Outputs
OUTPUT_NORM_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_normalized_final_injected"
OUTPUT_DENORM_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_denormalized_final_injected"
GT_METRIC_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.gt_metric_issues"

# External Delta paths
GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
OUTPUT_NORM_PATH = f"{GOLD_BASE_PATH}/fact_sales_normalized_final_injected"
OUTPUT_DENORM_PATH = f"{GOLD_BASE_PATH}/fact_sales_denormalized_final_injected"
GT_METRIC_PATH = f"{GOLD_BASE_PATH}/gt_metric_issues"

# Slightly higher but still realistic counts
TRANSACTION_VOLUME_ANOMALY_COUNT = 12
REVENUE_ANOMALY_COUNT = 10
PARTIAL_BATCH_DROP_COUNT = 8
TIMESTAMP_PARSE_ISSUE_COUNT = 6
GRADUAL_DEGRADATION_COUNT = 10
JOIN_EXPLOSION_COUNT = 6

KEY_COL = "sales_sk"
BUSINESS_ID_COL = "sales_id"
DATE_COL = "sales_date"
AMOUNT_COL = "total_amount"

# COMMAND ----------

# MAGIC %md
# MAGIC **helper functions**

# COMMAND ----------

def stable_sample(df, count: int, seed_label: str, key_col: str = KEY_COL):
    return (
        df.withColumn(
            "_sample_rank",
            F.row_number().over(
                Window.orderBy(F.xxhash64(F.col(key_col), F.lit(seed_label)))
            )
        )
        .filter(F.col("_sample_rank") <= count)
        .drop("_sample_rank")
    )

def anti_by_key(base_df, selected_df, key_col: str = KEY_COL):
    return base_df.join(
        selected_df.select(key_col).distinct(),
        on=key_col,
        how="left_anti"
    )

def add_metric_injection_audit(df, stage_name: str):
    return (
        df.withColumn("_metric_injected_at_utc", F.current_timestamp())
          .withColumn("_metric_injection_stage", F.lit(stage_name))
          .withColumn("_metric_injection_run_ts", F.lit(RUN_TS))
    )

def build_gt(df, issue_type: str, issue_note: str, issue_severity: str, table_name: str):
    select_cols = [c for c in [KEY_COL, BUSINESS_ID_COL, DATE_COL] if c in df.columns]
    return (
        df.select(*select_cols)
          .withColumn("issue_type", F.lit(issue_type))
          .withColumn("table_name", F.lit(table_name))
          .withColumn("issue_severity", F.lit(issue_severity))
          .withColumn("issue_note", F.lit(issue_note))
    )

def union_all(dfs):
    out = dfs[0]
    for d in dfs[1:]:
        out = out.unionByName(d, allowMissingColumns=True)
    return out

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

# COMMAND ----------

# MAGIC %md
# MAGIC **read source tables**

# COMMAND ----------

df_norm_input = spark.table(INPUT_NORM_TBL)
df_denorm_input = spark.table(INPUT_DENORM_TBL)

print("Input rows:")
print("fact_sales_normalized_injected :", df_norm_input.count())
print("fact_sales_denormalized_promo_injected:", df_denorm_input.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **initialize working copies**

# COMMAND ----------

df_norm_work = df_norm_input
df_denorm_work = df_denorm_input

gt_frames = []

# COMMAND ----------

# MAGIC %md
# MAGIC **inject transaction volume anomaly**

# COMMAND ----------

volume_rows = stable_sample(
    df_norm_work,
    TRANSACTION_VOLUME_ANOMALY_COUNT,
    seed_label="transaction_volume_anomaly"
)

# Simulate a replay-style spike in a small reporting slice
df_norm_work = df_norm_work.unionByName(volume_rows)

gt_volume = build_gt(
    volume_rows,
    issue_type="transaction_volume_anomaly",
    issue_note="Simulated abnormal increase in transaction volume for a selected reporting slice.",
    issue_severity="high",
    table_name="fact_sales_normalized_final_injected"
)

gt_frames.append(gt_volume)

print("Transaction volume anomaly rows injected:", volume_rows.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject revenue anomaly**

# COMMAND ----------

revenue_rows = stable_sample(
    anti_by_key(df_norm_work, volume_rows),
    REVENUE_ANOMALY_COUNT,
    seed_label="revenue_anomaly"
)

df_revenue_anomaly = (
    revenue_rows
    .withColumn(
        AMOUNT_COL,
        F.when((F.col(KEY_COL) % 2) == 0, F.col(AMOUNT_COL) * F.lit(4.0))
         .otherwise(F.col(AMOUNT_COL) * F.lit(0.25))
    )
)

df_norm_work = anti_by_key(df_norm_work, revenue_rows).unionByName(df_revenue_anomaly)

gt_revenue = build_gt(
    df_revenue_anomaly,
    issue_type="revenue_anomaly",
    issue_note="Simulated abnormal revenue spike or dip by distorting sales amounts in a selected slice.",
    issue_severity="high",
    table_name="fact_sales_normalized_final_injected"
)

gt_frames.append(gt_revenue)

print("Revenue anomaly rows injected:", df_revenue_anomaly.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject partial batch load**

# COMMAND ----------

partial_rows = stable_sample(
    anti_by_key(df_norm_work, df_revenue_anomaly),
    PARTIAL_BATCH_DROP_COUNT,
    seed_label="partial_batch_load"
)

# Simulate missing subset of expected rows by removing them
df_norm_work = anti_by_key(df_norm_work, partial_rows)

gt_partial = build_gt(
    partial_rows,
    issue_type="partial_batch_load",
    issue_note="Simulated incomplete batch arrival where a subset of expected rows was missing from the load.",
    issue_severity="high",
    table_name="fact_sales_normalized_final_injected"
)

gt_frames.append(gt_partial)

print("Partial batch load rows removed:", partial_rows.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject timestamp / date parsing issue**

# COMMAND ----------

time_rows = stable_sample(
    anti_by_key(df_norm_work, partial_rows),
    TIMESTAMP_PARSE_ISSUE_COUNT,
    seed_label="timestamp_date_parsing_issue"
)

df_time_issue = (
    time_rows
    .withColumn(
        DATE_COL,
        F.when((F.col(KEY_COL) % 2) == 0, F.expr(f"{DATE_COL} + INTERVAL 1 DAY"))
         .otherwise(F.expr(f"{DATE_COL} - INTERVAL 1 DAY"))
    )
)

df_norm_work = anti_by_key(df_norm_work, time_rows).unionByName(df_time_issue)

gt_time = build_gt(
    df_time_issue,
    issue_type="timestamp_date_parsing_issue",
    issue_note="Simulated date parsing issue by shifting transaction dates into adjacent reporting periods.",
    issue_severity="medium",
    table_name="fact_sales_normalized_final_injected"
)

gt_frames.append(gt_time)

print("Timestamp/date parsing issue rows injected:", df_time_issue.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject gradual data quality degradation**

# COMMAND ----------

degradation_rows = stable_sample(
    df_denorm_work,
    GRADUAL_DEGRADATION_COUNT,
    seed_label="gradual_data_quality_degradation"
)

df_degradation = (
    degradation_rows
    .withColumn("_degrade_rank", F.row_number().over(Window.orderBy(F.col(KEY_COL))))
    .withColumn(
        "customer_segment",
        F.when(F.col("_degrade_rank") <= 3, F.col("customer_segment"))
         .when(F.col("_degrade_rank") <= 7, F.lit(None))
         .otherwise(F.lit(""))
    )
    .withColumn(
        "store_location",
        F.when(F.col("_degrade_rank") <= 3, F.col("store_location"))
         .when(F.col("_degrade_rank") <= 7, F.lit(None))
         .otherwise(F.lit("Unknown"))
    )
    .drop("_degrade_rank")
)

df_denorm_work = anti_by_key(df_denorm_work, degradation_rows).unionByName(df_degradation)

gt_degradation = build_gt(
    df_degradation,
    issue_type="gradual_data_quality_degradation",
    issue_note="Simulated progressive deterioration of reporting attributes over a selected slice.",
    issue_severity="medium",
    table_name="fact_sales_denormalized_final_injected"
)

gt_frames.append(gt_degradation)

print("Gradual degradation rows injected:", df_degradation.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject one-to-many join explosion**

# COMMAND ----------

join_rows = stable_sample(
    anti_by_key(df_norm_work, df_time_issue),
    JOIN_EXPLOSION_COUNT,
    seed_label="one_to_many_join_explosion"
)

# Simulate row multiplication effect by duplicating a small slice
df_norm_work = df_norm_work.unionByName(join_rows)

gt_join = build_gt(
    join_rows,
    issue_type="one_to_many_join_explosion",
    issue_note="Simulated row multiplication effect similar to a non-unique enrichment join.",
    issue_severity="high",
    table_name="fact_sales_normalized_final_injected"
)

gt_frames.append(gt_join)

print("One-to-many join explosion rows injected:", join_rows.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **finalize output tables**

# COMMAND ----------

df_norm_final = add_metric_injection_audit(df_norm_work, "03c_metric_anomalies")
df_denorm_final = add_metric_injection_audit(df_denorm_work, "03c_metric_anomalies")

# COMMAND ----------

# MAGIC %md
# MAGIC **build ground-truth table**

# COMMAND ----------

df_gt_metric = (
    union_all(gt_frames)
    .withColumn("_gt_created_at_utc", F.current_timestamp())
    .withColumn("_gt_run_ts", F.lit(RUN_TS))
)

display(df_gt_metric)

# COMMAND ----------

# MAGIC %md
# MAGIC **write external Delta outputs**

# COMMAND ----------

(
    df_norm_final.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_NORM_PATH)
)

(
    df_denorm_final.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_DENORM_PATH)
)

(
    df_gt_metric.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(GT_METRIC_PATH)
)

register_external_delta_table(OUTPUT_NORM_TBL, OUTPUT_NORM_PATH)
register_external_delta_table(OUTPUT_DENORM_TBL, OUTPUT_DENORM_PATH)
register_external_delta_table(GT_METRIC_TBL, GT_METRIC_PATH)

print("External Delta outputs written and registered successfully:")
print(OUTPUT_NORM_TBL, "->", OUTPUT_NORM_PATH)
print(OUTPUT_DENORM_TBL, "->", OUTPUT_DENORM_PATH)
print(GT_METRIC_TBL, "->", GT_METRIC_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **summary**

# COMMAND ----------

summary_rows = [
    ("fact_sales_normalized_final_injected", spark.table(OUTPUT_NORM_TBL).count()),
    ("fact_sales_denormalized_final_injected", spark.table(OUTPUT_DENORM_TBL).count()),
    ("gt_metric_issues", spark.table(GT_METRIC_TBL).count()),
]

summary_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_summary = spark.createDataFrame(summary_rows, schema=summary_schema)
display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **issue counts by type**

# COMMAND ----------

display(
    spark.table(GT_METRIC_TBL)
         .groupBy("issue_type", "table_name", "issue_severity")
         .count()
         .orderBy("issue_type")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample checks**

# COMMAND ----------

display(spark.table(OUTPUT_NORM_TBL).limit(20))
display(spark.table(OUTPUT_DENORM_TBL).limit(20))
display(spark.table(GT_METRIC_TBL).limit(20))