# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 03a_inject_record_level_issues
# MAGIC **Purpose:**
# MAGIC Inject realistic record-level data quality issues into Silver-layer retail tables and create ground-truth records for downstream evaluation.
# MAGIC
# MAGIC **Issues injected:**
# MAGIC 1. Duplicate transaction
# MAGIC 2. Missing dimension references
# MAGIC 3. Wrong surrogate key mapping
# MAGIC 4. Missing business-critical attributes
# MAGIC 5. Business rule violations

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
SILVER_SCHEMA = "silver"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

# Inputs
FACT_NORM_SRC = f"{CATALOG_NAME}.{SILVER_SCHEMA}.fact_sales_normalized"
FACT_DENORM_SRC = f"{CATALOG_NAME}.{SILVER_SCHEMA}.fact_sales_denormalized"
DIM_CUSTOMERS_SRC = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_customers"
DIM_PRODUCTS_SRC = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_products"
DIM_STORES_SRC = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_stores"
DIM_CAMPAIGNS_SRC = f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_campaigns"

# Outputs
FACT_NORM_OUT = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_normalized_injected"
FACT_DENORM_OUT = f"{CATALOG_NAME}.{GOLD_SCHEMA}.fact_sales_denormalized_injected"
GT_RECORD_OUT = f"{CATALOG_NAME}.{GOLD_SCHEMA}.gt_record_level_issues"

# External Delta paths
GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
FACT_NORM_OUT_PATH = f"{GOLD_BASE_PATH}/fact_sales_normalized_injected"
FACT_DENORM_OUT_PATH = f"{GOLD_BASE_PATH}/fact_sales_denormalized_injected"
GT_RECORD_OUT_PATH = f"{GOLD_BASE_PATH}/gt_record_level_issues"

# Smaller injection sizes
DUPLICATE_REPLAY_COUNT = 8
MISSING_DIM_REF_COUNT = 8
WRONG_SURROGATE_MAP_COUNT = 6
MISSING_BUSINESS_ATTR_COUNT = 8
BUSINESS_RULE_VIOLATION_COUNT = 4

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

def add_record_injection_audit(df, stage_name: str):
    return (
        df.withColumn("_record_injected_at_utc", F.current_timestamp())
          .withColumn("_record_injection_stage", F.lit(stage_name))
          .withColumn("_record_injection_run_ts", F.lit(RUN_TS))
    )

def build_gt(df, issue_type: str, issue_note: str, issue_severity: str, table_name: str):
    select_cols = [c for c in [KEY_COL, BUSINESS_ID_COL] if c in df.columns]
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

def next_invalid_key(df, key_col: str) -> int:
    max_key = df.agg(F.max(key_col)).first()[0]
    return int(max_key) + 1000 if max_key is not None else 999999

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{GOLD_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC **read source tables**

# COMMAND ----------

df_fact_norm_src = spark.table(FACT_NORM_SRC)
df_fact_denorm_src = spark.table(FACT_DENORM_SRC)

df_dim_customers = spark.table(DIM_CUSTOMERS_SRC)
df_dim_products = spark.table(DIM_PRODUCTS_SRC)
df_dim_stores = spark.table(DIM_STORES_SRC)
df_dim_campaigns = spark.table(DIM_CAMPAIGNS_SRC)

INVALID_CUSTOMER_SK = next_invalid_key(df_dim_customers, "customer_sk")
INVALID_PRODUCT_SK = next_invalid_key(df_dim_products, "product_sk")
INVALID_STORE_SK = next_invalid_key(df_dim_stores, "store_sk")
INVALID_CAMPAIGN_SK = next_invalid_key(df_dim_campaigns, "campaign_sk")

print("Source rows:")
print("fact_sales_normalized :", df_fact_norm_src.count())
print("fact_sales_denormalized:", df_fact_denorm_src.count())

print("Generated invalid surrogate keys:")
print("INVALID_CUSTOMER_SK:", INVALID_CUSTOMER_SK)
print("INVALID_PRODUCT_SK :", INVALID_PRODUCT_SK)
print("INVALID_STORE_SK   :", INVALID_STORE_SK)
print("INVALID_CAMPAIGN_SK:", INVALID_CAMPAIGN_SK)

# COMMAND ----------

# MAGIC %md
# MAGIC **base working copies**

# COMMAND ----------

df_fact_norm_work = df_fact_norm_src
df_fact_denorm_work = df_fact_denorm_src

gt_frames = []

# COMMAND ----------

# MAGIC %md
# MAGIC **inject duplicate transaction replay**

# COMMAND ----------

dup_rows = stable_sample(
    df_fact_norm_work,
    DUPLICATE_REPLAY_COUNT,
    seed_label="duplicate_transaction_replay"
)

df_fact_norm_work = df_fact_norm_work.unionByName(dup_rows)

gt_dup = build_gt(
    dup_rows,
    issue_type="duplicate_transaction_replay",
    issue_note="Simulated replay of an already-processed transaction slice due to upstream batch retry.",
    issue_severity="high",
    table_name="fact_sales_normalized_injected"
)

gt_frames.append(gt_dup)

print("Duplicate replay rows injected:", dup_rows.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject missing dimension references**

# COMMAND ----------

missing_dim_rows = stable_sample(
    anti_by_key(df_fact_norm_work, dup_rows),
    MISSING_DIM_REF_COUNT,
    seed_label="missing_dimension_reference"
)

df_missing_dim = (
    missing_dim_rows
    .withColumn(
        "customer_sk",
        F.when((F.col(KEY_COL) % 4) == 0, F.lit(INVALID_CUSTOMER_SK)).otherwise(F.col("customer_sk"))
    )
    .withColumn(
        "product_sk",
        F.when((F.col(KEY_COL) % 4) == 1, F.lit(INVALID_PRODUCT_SK)).otherwise(F.col("product_sk"))
    )
    .withColumn(
        "store_sk",
        F.when((F.col(KEY_COL) % 4) == 2, F.lit(INVALID_STORE_SK)).otherwise(F.col("store_sk"))
    )
    .withColumn(
        "campaign_sk",
        F.when((F.col(KEY_COL) % 4) == 3, F.lit(INVALID_CAMPAIGN_SK)).otherwise(F.col("campaign_sk"))
    )
)

df_fact_norm_work = anti_by_key(df_fact_norm_work, missing_dim_rows).unionByName(df_missing_dim)

gt_missing_dim = build_gt(
    df_missing_dim,
    issue_type="missing_dimension_reference",
    issue_note="Simulated unresolved dimension references caused by failed surrogate key lookup or late-arriving dimensions.",
    issue_severity="high",
    table_name="fact_sales_normalized_injected"
)

gt_frames.append(gt_missing_dim)

print("Missing dimension reference rows injected:", df_missing_dim.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject wrong surrogate key mapping**

# COMMAND ----------

wrong_map_rows = stable_sample(
    anti_by_key(df_fact_norm_work, df_missing_dim),
    WRONG_SURROGATE_MAP_COUNT,
    seed_label="wrong_surrogate_key_mapping"
)

cust_min, cust_max = df_dim_customers.agg(F.min("customer_sk"), F.max("customer_sk")).first()
prod_min, prod_max = df_dim_products.agg(F.min("product_sk"), F.max("product_sk")).first()

cust_replacement = cust_max if cust_max is not None else 1
cust_fallback = cust_min if cust_min is not None else 1
prod_replacement = prod_max if prod_max is not None else 1
prod_fallback = prod_min if prod_min is not None else 1

df_wrong_map = (
    wrong_map_rows
    .withColumn(
        "customer_sk",
        F.when(
            (F.col(KEY_COL) % 2) == 0,
            F.when(F.col("customer_sk") != F.lit(cust_replacement), F.lit(cust_replacement)).otherwise(F.lit(cust_fallback))
        ).otherwise(F.col("customer_sk"))
    )
    .withColumn(
        "product_sk",
        F.when(
            (F.col(KEY_COL) % 2) == 1,
            F.when(F.col("product_sk") != F.lit(prod_replacement), F.lit(prod_replacement)).otherwise(F.lit(prod_fallback))
        ).otherwise(F.col("product_sk"))
    )
)

df_fact_norm_work = anti_by_key(df_fact_norm_work, wrong_map_rows).unionByName(df_wrong_map)

gt_wrong_map = build_gt(
    df_wrong_map,
    issue_type="wrong_surrogate_key_mapping",
    issue_note="Simulated incorrect surrogate key lookup that linked facts to the wrong valid dimension members.",
    issue_severity="high",
    table_name="fact_sales_normalized_injected"
)

gt_frames.append(gt_wrong_map)

print("Wrong surrogate mapping rows injected:", df_wrong_map.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject missing business-critical attributes**

# COMMAND ----------

missing_attr_rows = stable_sample(
    df_fact_denorm_work,
    MISSING_BUSINESS_ATTR_COUNT,
    seed_label="missing_business_critical_attribute"
)

df_missing_attr = (
    missing_attr_rows
    .withColumn(
        "customer_segment",
        F.when((F.col(KEY_COL) % 4) == 0, F.lit(None)).otherwise(F.col("customer_segment"))
    )
    .withColumn(
        "campaign_name",
        F.when((F.col(KEY_COL) % 4) == 1, F.lit(None)).otherwise(F.col("campaign_name"))
    )
    .withColumn(
        "store_location",
        F.when((F.col(KEY_COL) % 4) == 2, F.lit(None)).otherwise(F.col("store_location"))
    )
    .withColumn(
        "category",
        F.when((F.col(KEY_COL) % 4) == 3, F.lit(None)).otherwise(F.col("category"))
    )
)

df_fact_denorm_work = anti_by_key(df_fact_denorm_work, missing_attr_rows).unionByName(df_missing_attr)

gt_missing_attr = build_gt(
    df_missing_attr,
    issue_type="missing_business_critical_attribute",
    issue_note="Simulated partial enrichment failure that removed reporting-critical descriptive attributes.",
    issue_severity="medium",
    table_name="fact_sales_denormalized_injected"
)

gt_frames.append(gt_missing_attr)

print("Missing business-critical attribute rows injected:", df_missing_attr.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **inject business rule violations**

# COMMAND ----------

rule_rows = stable_sample(
    anti_by_key(df_fact_norm_work, df_wrong_map),
    BUSINESS_RULE_VIOLATION_COUNT,
    seed_label="business_rule_violation"
)

df_rule_violation = (
    rule_rows
    .withColumn(
        "total_amount",
        F.when((F.col(KEY_COL) % 2) == 0, F.lit(-25.0)).otherwise(F.lit(999999.99))
    )
)

df_fact_norm_work = anti_by_key(df_fact_norm_work, rule_rows).unionByName(df_rule_violation)

gt_rule_violation = build_gt(
    df_rule_violation,
    issue_type="business_rule_violation",
    issue_note="Simulated invalid business values such as negative or unrealistic sales amounts.",
    issue_severity="high",
    table_name="fact_sales_normalized_injected"
)

gt_frames.append(gt_rule_violation)

print("Business rule violation rows injected:", df_rule_violation.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **finalize injected tables**

# COMMAND ----------

df_fact_norm_final = add_record_injection_audit(df_fact_norm_work, "03a_record_level_issues")
df_fact_denorm_final = add_record_injection_audit(df_fact_denorm_work, "03a_record_level_issues")

# COMMAND ----------

# MAGIC %md
# MAGIC **build ground truth table**

# COMMAND ----------

df_gt_record = (
    union_all(gt_frames)
    .withColumn("_gt_created_at_utc", F.current_timestamp())
    .withColumn("_gt_run_ts", F.lit(RUN_TS))
)

display(df_gt_record)

# COMMAND ----------

# MAGIC %md
# MAGIC **write external Delta outputs**

# COMMAND ----------

(
    df_fact_norm_final.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(FACT_NORM_OUT_PATH)
)

(
    df_fact_denorm_final.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(FACT_DENORM_OUT_PATH)
)

(
    df_gt_record.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(GT_RECORD_OUT_PATH)
)

register_external_delta_table(FACT_NORM_OUT, FACT_NORM_OUT_PATH)
register_external_delta_table(FACT_DENORM_OUT, FACT_DENORM_OUT_PATH)
register_external_delta_table(GT_RECORD_OUT, GT_RECORD_OUT_PATH)

print("External Delta outputs written and registered successfully:")
print(FACT_NORM_OUT, "->", FACT_NORM_OUT_PATH)
print(FACT_DENORM_OUT, "->", FACT_DENORM_OUT_PATH)
print(GT_RECORD_OUT, "->", GT_RECORD_OUT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **summary**

# COMMAND ----------

summary_rows = [
    ("fact_sales_normalized_injected", spark.table(FACT_NORM_OUT).count()),
    ("fact_sales_denormalized_injected", spark.table(FACT_DENORM_OUT).count()),
    ("gt_record_level_issues", spark.table(GT_RECORD_OUT).count()),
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
    spark.table(GT_RECORD_OUT)
         .groupBy("issue_type", "table_name", "issue_severity")
         .count()
         .orderBy("issue_type")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample checks**

# COMMAND ----------

display(spark.table(FACT_NORM_OUT).limit(20))
display(spark.table(FACT_DENORM_OUT).limit(20))
display(spark.table(GT_RECORD_OUT).limit(20))