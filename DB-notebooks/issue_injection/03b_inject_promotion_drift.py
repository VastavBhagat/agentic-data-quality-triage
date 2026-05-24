# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 03b_inject_promotion_drift
# MAGIC **Purpose:**
# MAGIC Inject realistic promotion and campaign behavior issues into the denormalized Gold working table and create ground-truth records.
# MAGIC
# MAGIC **Issues injected:**
# MAGIC 1. Promotion_campaign drift
# MAGIC 2. Campaign attribute inconsistency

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

INPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_denormalized_injected"

OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_denormalized_promo_injected"
GT_PROMOTION_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.gt_promotion_issues"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
OUTPUT_PATH = f"{GOLD_BASE_PATH}/fact_sales_denormalized_promo_injected"
GT_PROMOTION_PATH = f"{GOLD_BASE_PATH}/gt_promotion_issues"

# Small realistic counts
PROMO_DRIFT_COUNT = 6
CAMPAIGN_ATTR_INCONSISTENCY_COUNT = 5

KEY_COL = "sales_sk"
BUSINESS_ID_COL = "sales_id"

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

def add_promotion_injection_audit(df, stage_name: str):
    return (
        df.withColumn("_promotion_injected_at_utc", F.current_timestamp())
          .withColumn("_promotion_injection_stage", F.lit(stage_name))
          .withColumn("_promotion_injection_run_ts", F.lit(RUN_TS))
    )

def build_gt(df, issue_type: str, issue_note: str, issue_severity: str, table_name: str):
    select_cols = [c for c in [KEY_COL, BUSINESS_ID_COL, "campaign_sk", "campaign_name"] if c in df.columns]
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
# MAGIC **read source table**

# COMMAND ----------

df_input = spark.table(INPUT_TBL)

print("Input rows:", df_input.count())
display(df_input.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **base working copy**

# COMMAND ----------

df_work = df_input
gt_frames = []

# COMMAND ----------

# MAGIC %md
# MAGIC **prepare realistic replacement values**

# COMMAND ----------

campaign_values = [
    r["campaign_name"]
    for r in df_input.select("campaign_name")
                     .filter(F.col("campaign_name").isNotNull())
                     .distinct()
                     .collect()
]

category_values = [
    r["category"]
    for r in df_input.select("category")
                     .filter(F.col("category").isNotNull())
                     .distinct()
                     .collect()
]

store_location_values = [
    r["store_location"]
    for r in df_input.select("store_location")
                     .filter(F.col("store_location").isNotNull())
                     .distinct()
                     .collect()
]

store_type_values = [
    r["store_type"]
    for r in df_input.select("store_type")
                     .filter(F.col("store_type").isNotNull())
                     .distinct()
                     .collect()
]

replacement_campaign_a = campaign_values[-1] if len(campaign_values) > 0 else None
replacement_campaign_b = campaign_values[0] if len(campaign_values) > 0 else None
replacement_category = category_values[-1] if len(category_values) > 0 else None
replacement_store_location = store_location_values[-1] if len(store_location_values) > 0 else None
replacement_store_type = store_type_values[-1] if len(store_type_values) > 0 else None

print("Prepared realistic replacement values.")

# COMMAND ----------

# MAGIC %md
# MAGIC **inject promotion / campaign drift**

# COMMAND ----------

promo_rows = stable_sample(
    df_work,
    PROMO_DRIFT_COUNT,
    seed_label="promotion_campaign_drift"
)

df_promo_drift = (
    promo_rows
    .withColumn(
        "campaign_name",
        F.when(
            F.col("campaign_name").isNotNull() & F.lit(replacement_campaign_a is not None),
            F.lit(replacement_campaign_a)
        ).otherwise(F.col("campaign_name"))
    )
    .withColumn(
        "category",
        F.when(
            F.col("category").isNotNull() & F.lit(replacement_category is not None),
            F.lit(replacement_category)
        ).otherwise(F.col("category"))
    )
)

df_work = anti_by_key(df_work, promo_rows).unionByName(df_promo_drift)

gt_promo_drift = build_gt(
    df_promo_drift,
    issue_type="promotion_campaign_drift",
    issue_note="Simulated abnormal shift in campaign-facing reporting behavior using valid but drifted campaign/category values.",
    issue_severity="medium",
    table_name="fact_sales_denormalized_promo_injected"
)

gt_frames.append(gt_promo_drift)

print("Promotion drift rows injected:", df_promo_drift.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject campaign attribute inconsistency**

# COMMAND ----------

attr_rows = stable_sample(
    anti_by_key(df_work, df_promo_drift),
    CAMPAIGN_ATTR_INCONSISTENCY_COUNT,
    seed_label="campaign_attribute_inconsistency"
)

df_campaign_attr_issue = (
    attr_rows
    .withColumn(
        "campaign_name",
        F.when(
            F.col("campaign_name").isNotNull() & F.lit(replacement_campaign_b is not None),
            F.lit(replacement_campaign_b)
        ).otherwise(F.col("campaign_name"))
    )
    .withColumn(
        "store_location",
        F.when(
            F.col("store_location").isNotNull() & F.lit(replacement_store_location is not None),
            F.lit(replacement_store_location)
        ).otherwise(F.col("store_location"))
    )
    .withColumn(
        "store_type",
        F.when(
            F.col("store_type").isNotNull() & F.lit(replacement_store_type is not None),
            F.lit(replacement_store_type)
        ).otherwise(F.col("store_type"))
    )
)

df_work = anti_by_key(df_work, attr_rows).unionByName(df_campaign_attr_issue)

gt_campaign_attr = build_gt(
    df_campaign_attr_issue,
    issue_type="campaign_attribute_inconsistency",
    issue_note="Simulated subtle inconsistency in campaign-facing descriptive attributes using valid but mismatched reporting values.",
    issue_severity="medium",
    table_name="fact_sales_denormalized_promo_injected"
)

gt_frames.append(gt_campaign_attr)

print("Campaign attribute inconsistency rows injected:", df_campaign_attr_issue.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **finalize output table**

# COMMAND ----------

df_output = add_promotion_injection_audit(df_work, "03b_promotion_drift")

# COMMAND ----------

# MAGIC %md
# MAGIC **build ground truth table**

# COMMAND ----------

df_gt_promotion = (
    union_all(gt_frames)
    .withColumn("_gt_created_at_utc", F.current_timestamp())
    .withColumn("_gt_run_ts", F.lit(RUN_TS))
)

display(df_gt_promotion)

# COMMAND ----------

# MAGIC %md
# MAGIC **write outputs**

# COMMAND ----------

(
    df_output.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

(
    df_gt_promotion.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(GT_PROMOTION_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)
register_external_delta_table(GT_PROMOTION_TBL, GT_PROMOTION_PATH)

print("External Delta outputs written and registered successfully:")
print(OUTPUT_TBL, "->", OUTPUT_PATH)
print(GT_PROMOTION_TBL, "->", GT_PROMOTION_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

summary_rows = [
    ("fact_sales_denormalized_promo_injected", spark.table(OUTPUT_TBL).count()),
    ("gt_promotion_issues", spark.table(GT_PROMOTION_TBL).count()),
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
    spark.table(GT_PROMOTION_TBL)
         .groupBy("issue_type", "table_name", "issue_severity")
         .count()
         .orderBy("issue_type")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample checks**

# COMMAND ----------

display(spark.table(OUTPUT_TBL).limit(20))
display(spark.table(GT_PROMOTION_TBL).limit(20))