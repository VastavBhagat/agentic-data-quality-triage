# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 04_run_baseline_detection
# MAGIC **Purpose:**
# MAGIC Run baseline data quality detection using rule-based checks and simple anomaly checks on injected Gold tables.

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
SILVER_SCHEMA = "silver"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

INPUT_NORM_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_normalized_final_injected"
INPUT_DENORM_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_denormalized_final_injected"

DIM_CUSTOMERS_TBL = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_customers"
DIM_PRODUCTS_TBL = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_products"
DIM_STORES_TBL = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_stores"
DIM_CAMPAIGNS_TBL = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_campaigns"

OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.issues_detected"
OUTPUT_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold/issues_detected"

KEY_COL = "sales_sk"
BUSINESS_ID_COL = "sales_id"
DATE_COL = "sales_date"
AMOUNT_COL = "total_amount"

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

def make_issue_df(
    df,
    issue_type: str,
    table_name: str,
    severity: str,
    issue_description: str,
    affected_records_col: str = None
):
    select_cols = [c for c in [KEY_COL, BUSINESS_ID_COL] if c in df.columns]

    if affected_records_col and affected_records_col in df.columns:
        select_cols.append(affected_records_col)

    out = df.select(*select_cols)

    if affected_records_col and affected_records_col in out.columns:
        if affected_records_col != "affected_records":
            out = out.withColumn("affected_records", F.col(affected_records_col).cast("long")).drop(affected_records_col)
        else:
            out = out.withColumn("affected_records", F.col("affected_records").cast("long"))
    else:
        out = out.withColumn("affected_records", F.lit(1).cast("long"))

    out = (
        out.withColumn("issue_type", F.lit(issue_type))
           .withColumn("table_name", F.lit(table_name))
           .withColumn("severity", F.lit(severity))
           .withColumn("issue_description", F.lit(issue_description))
    )
    return out

def union_all(dfs):
    out = dfs[0]
    for d in dfs[1:]:
        out = out.unionByName(d, allowMissingColumns=True)
    return out

# COMMAND ----------

# MAGIC %md
# MAGIC **read source tables**

# COMMAND ----------

df_norm = spark.table(INPUT_NORM_TBL)
df_denorm = spark.table(INPUT_DENORM_TBL)

df_dim_customers = spark.table(DIM_CUSTOMERS_TBL).select("customer_sk").distinct()
df_dim_products = spark.table(DIM_PRODUCTS_TBL).select("product_sk").distinct()
df_dim_stores = spark.table(DIM_STORES_TBL).select("store_sk").distinct()
df_dim_campaigns = spark.table(DIM_CAMPAIGNS_TBL).select("campaign_sk").distinct()

print("Normalized rows :", df_norm.count())
print("Denormalized rows:", df_denorm.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **detect duplicate transactions**

# COMMAND ----------

df_duplicates = (
    df_norm.groupBy(BUSINESS_ID_COL)
           .agg(F.count("*").alias("duplicate_count"))
           .filter(F.col("duplicate_count") > 1)
           .withColumn(KEY_COL, F.lit(None).cast("long"))
           .select(KEY_COL, BUSINESS_ID_COL, "duplicate_count")
)

issues_duplicates = make_issue_df(
    df_duplicates,
    issue_type="duplicate_transaction_detected",
    table_name="fact_sales_normalized_final_injected",
    severity="high",
    issue_description="Duplicate transaction IDs detected in normalized fact table.",
    affected_records_col="duplicate_count"
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect missing dimension references using anti-joins**

# COMMAND ----------

df_missing_customer_ref = (
    df_norm.filter(F.col("customer_sk").isNotNull())
           .join(df_dim_customers, on="customer_sk", how="left_anti")
           .select(KEY_COL, BUSINESS_ID_COL)
)

df_missing_product_ref = (
    df_norm.filter(F.col("product_sk").isNotNull())
           .join(df_dim_products, on="product_sk", how="left_anti")
           .select(KEY_COL, BUSINESS_ID_COL)
)

df_missing_store_ref = (
    df_norm.filter(F.col("store_sk").isNotNull())
           .join(df_dim_stores, on="store_sk", how="left_anti")
           .select(KEY_COL, BUSINESS_ID_COL)
)

df_missing_campaign_ref = (
    df_norm.filter(F.col("campaign_sk").isNotNull())
           .join(df_dim_campaigns, on="campaign_sk", how="left_anti")
           .select(KEY_COL, BUSINESS_ID_COL)
)

df_missing_refs = (
    df_missing_customer_ref
    .unionByName(df_missing_product_ref)
    .unionByName(df_missing_store_ref)
    .unionByName(df_missing_campaign_ref)
    .dropDuplicates([KEY_COL, BUSINESS_ID_COL])
)

issues_missing_refs = make_issue_df(
    df_missing_refs,
    issue_type="missing_dimension_reference_detected",
    table_name="fact_sales_normalized_final_injected",
    severity="high",
    issue_description="Fact rows contain unresolved dimension references."
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect missing business-critical attributes**

# COMMAND ----------

df_missing_attrs = df_denorm.filter(
    F.col("customer_segment").isNull() |
    F.col("campaign_name").isNull() |
    F.col("store_location").isNull() |
    F.col("category").isNull() |
    (F.col("customer_segment") == "") |
    (F.col("store_location") == "")
)

issues_missing_attrs = make_issue_df(
    df_missing_attrs,
    issue_type="missing_business_attribute_detected",
    table_name="fact_sales_denormalized_final_injected",
    severity="medium",
    issue_description="Missing business-critical descriptive attributes detected in denormalized fact table."
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect business rule violations**

# COMMAND ----------

df_rule_violations = df_norm.filter(
    (F.col(AMOUNT_COL) < 0) |
    (F.col(AMOUNT_COL) > 100000)
)

issues_rule_violations = make_issue_df(
    df_rule_violations,
    issue_type="business_rule_violation_detected",
    table_name="fact_sales_normalized_final_injected",
    severity="high",
    issue_description="Invalid business values detected, such as negative or unrealistic sales amounts."
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect transaction volume anomalies**

# COMMAND ----------

df_daily_volume = (
    df_norm.groupBy(F.to_date(F.col(DATE_COL)).alias("sales_day"))
           .agg(F.count("*").alias("txn_count"))
)

volume_stats = df_daily_volume.agg(
    F.avg("txn_count").alias("avg_txn_count"),
    F.stddev("txn_count").alias("std_txn_count")
).collect()[0]

avg_txn_count = volume_stats["avg_txn_count"] if volume_stats["avg_txn_count"] is not None else 0
std_txn_count = volume_stats["std_txn_count"] if volume_stats["std_txn_count"] is not None else 0

upper_txn_threshold = avg_txn_count + (2 * std_txn_count)
lower_txn_threshold = avg_txn_count - (2 * std_txn_count)

df_volume_anomaly_days = (
    df_daily_volume.filter(
        (F.col("txn_count") > F.lit(upper_txn_threshold)) |
        (F.col("txn_count") < F.lit(lower_txn_threshold))
    )
    .withColumn(KEY_COL, F.lit(None).cast("long"))
    .withColumn(BUSINESS_ID_COL, F.concat(F.lit("day_"), F.col("sales_day").cast("string")))
    .withColumn("affected_records", F.lit(1).cast("long"))
)

issues_volume_anomaly = make_issue_df(
    df_volume_anomaly_days,
    issue_type="transaction_volume_anomaly_detected",
    table_name="fact_sales_normalized_final_injected",
    severity="high",
    issue_description="Abnormal transaction volume detected for one or more reporting days.",
    affected_records_col="affected_records"
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect revenue anomalies**

# COMMAND ----------

df_daily_revenue = (
    df_norm.groupBy(F.to_date(F.col(DATE_COL)).alias("sales_day"))
           .agg(F.sum(AMOUNT_COL).alias("daily_revenue"))
)

revenue_stats = df_daily_revenue.agg(
    F.avg("daily_revenue").alias("avg_daily_revenue"),
    F.stddev("daily_revenue").alias("std_daily_revenue")
).collect()[0]

avg_daily_revenue = revenue_stats["avg_daily_revenue"] if revenue_stats["avg_daily_revenue"] is not None else 0
std_daily_revenue = revenue_stats["std_daily_revenue"] if revenue_stats["std_daily_revenue"] is not None else 0

upper_revenue_threshold = avg_daily_revenue + (2 * std_daily_revenue)
lower_revenue_threshold = avg_daily_revenue - (2 * std_daily_revenue)

df_revenue_anomaly_days = (
    df_daily_revenue.filter(
        (F.col("daily_revenue") > F.lit(upper_revenue_threshold)) |
        (F.col("daily_revenue") < F.lit(lower_revenue_threshold))
    )
    .withColumn(KEY_COL, F.lit(None).cast("long"))
    .withColumn(BUSINESS_ID_COL, F.concat(F.lit("day_"), F.col("sales_day").cast("string")))
    .withColumn("affected_records", F.lit(1).cast("long"))
)

issues_revenue_anomaly = make_issue_df(
    df_revenue_anomaly_days,
    issue_type="revenue_anomaly_detected",
    table_name="fact_sales_normalized_final_injected",
    severity="high",
    issue_description="Abnormal daily revenue detected for one or more reporting days.",
    affected_records_col="affected_records"
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect timestamp/date issues**

# COMMAND ----------

df_timestamp_issues = df_norm.filter(
    F.col(DATE_COL).isNull() |
    (F.year(F.col(DATE_COL)) < 2000) |
    (F.year(F.col(DATE_COL)) > 2100)
)

issues_timestamp = make_issue_df(
    df_timestamp_issues,
    issue_type="timestamp_date_issue_detected",
    table_name="fact_sales_normalized_final_injected",
    severity="medium",
    issue_description="Potential timestamp/date parsing issue detected."
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect gradual degradation / weak quality signals**

# COMMAND ----------

df_gradual_degradation = df_denorm.filter(
    F.col("customer_segment").isNull() |
    F.col("store_location").isNull() |
    (F.col("store_location") == "Unknown")
)

issues_gradual_degradation = make_issue_df(
    df_gradual_degradation,
    issue_type="gradual_quality_degradation_detected",
    table_name="fact_sales_denormalized_final_injected",
    severity="medium",
    issue_description="Potential gradual degradation in reporting-facing descriptive attributes detected."
)

# COMMAND ----------

# MAGIC %md
# MAGIC **detect one-to-many join explosion indicators**

# COMMAND ----------

df_join_explosion = (
    df_norm.groupBy(BUSINESS_ID_COL)
           .agg(F.count("*").alias("row_count_per_sales_id"))
           .filter(F.col("row_count_per_sales_id") > 2)
           .withColumn(KEY_COL, F.lit(None).cast("long"))
           .select(KEY_COL, BUSINESS_ID_COL, "row_count_per_sales_id")
)

issues_join_explosion = make_issue_df(
    df_join_explosion,
    issue_type="join_explosion_indicator_detected",
    table_name="fact_sales_normalized_final_injected",
    severity="high",
    issue_description="Potential one-to-many join explosion indicator detected from excessive row multiplication.",
    affected_records_col="row_count_per_sales_id"
)

# COMMAND ----------

# MAGIC %md
# MAGIC **combine detected issues**

# COMMAND ----------

issue_frames = [
    issues_duplicates,
    issues_missing_refs,
    issues_missing_attrs,
    issues_rule_violations,
    issues_volume_anomaly,
    issues_revenue_anomaly,
    issues_timestamp,
    issues_gradual_degradation,
    issues_join_explosion,
]

df_issues_detected = (
    union_all(issue_frames)
    .withColumn("_detected_at_utc", F.current_timestamp())
    .withColumn("_baseline_run_ts", F.lit(RUN_TS))
)

# COMMAND ----------

# MAGIC %md
# MAGIC **write output**

# COMMAND ----------

(
    df_issues_detected.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)

print("Baseline detection output written successfully:")
print(OUTPUT_TBL, "->", OUTPUT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **summary**

# COMMAND ----------

summary_rows = [
    ("issues_detected", spark.table(OUTPUT_TBL).count())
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
    spark.table(OUTPUT_TBL)
         .groupBy("issue_type")
         .agg(
             F.count("*").alias("issue_rows"),
             F.sum("affected_records").alias("total_affected_records")
         )
         .orderBy("issue_type")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample checks**

# COMMAND ----------

display(spark.table(OUTPUT_TBL).limit(50))