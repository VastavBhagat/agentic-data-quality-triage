# Databricks notebook source
# MAGIC %md
# MAGIC #Notebook: 02_clean_bronze_to_silver
# MAGIC **Purpose:**
# MAGIC Read Bronze raw retail tables, apply cleaning and standardization, write Silver Delta tables, and register them as external Unity Catalog tables.
# MAGIC
# MAGIC **Inputs:**
# MAGIC dq_catalog.bronze.*_raw
# MAGIC
# MAGIC **Outputs:**
# MAGIC dq_catalog.silver.*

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
BRONZE_SCHEMA = "bronze"
SILVER_SCHEMA = "silver"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

BRONZE_TABLES = {
    "dim_campaigns_raw": "dim_campaigns",
    "dim_customers_raw": "dim_customers",
    "dim_dates_raw": "dim_dates",
    "dim_products_raw": "dim_products",
    "dim_salespersons_raw": "dim_salespersons",
    "dim_stores_raw": "dim_stores",
    "fact_sales_denormalized_raw": "fact_sales_denormalized",
    "fact_sales_normalized_raw": "fact_sales_normalized",
}

SILVER_DELTA_BASE = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/silver"

# COMMAND ----------

# MAGIC %md
# MAGIC **helper functions**

# COMMAND ----------

def bronze_table_name(raw_name: str) -> str:
    return f"{CATALOG_NAME}.{BRONZE_SCHEMA}.{raw_name}"

def silver_table_name(clean_name: str) -> str:
    return f"{CATALOG_NAME}.{SILVER_SCHEMA}.{clean_name}"

def silver_path(clean_name: str) -> str:
    return f"{SILVER_DELTA_BASE}/{clean_name}"

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

def trim_if_exists(df, cols):
    out = df
    for c in cols:
        if c in out.columns:
            out = out.withColumn(c, F.trim(F.col(c)))
    return out

def cast_if_exists(df, casts: dict):
    out = df
    for c, dtype in casts.items():
        if c in out.columns:
            out = out.withColumn(c, F.col(c).cast(dtype))
    return out

def add_silver_audit_columns(df):
    return (
        df.withColumn("_silver_processed_at_utc", F.current_timestamp())
          .withColumn("_silver_run_ts", F.lit(RUN_TS))
    )

# COMMAND ----------

# MAGIC %md
# MAGIC **create Silver schema**

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{SILVER_SCHEMA}")
print(f"Schema ready: {CATALOG_NAME}.{SILVER_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC **read Bronze tables**

# COMMAND ----------

df_dim_campaigns_raw = spark.table(bronze_table_name("dim_campaigns_raw"))
df_dim_customers_raw = spark.table(bronze_table_name("dim_customers_raw"))
df_dim_dates_raw = spark.table(bronze_table_name("dim_dates_raw"))
df_dim_products_raw = spark.table(bronze_table_name("dim_products_raw"))
df_dim_salespersons_raw = spark.table(bronze_table_name("dim_salespersons_raw"))
df_dim_stores_raw = spark.table(bronze_table_name("dim_stores_raw"))
df_fact_sales_denormalized_raw = spark.table(bronze_table_name("fact_sales_denormalized_raw"))
df_fact_sales_normalized_raw = spark.table(bronze_table_name("fact_sales_normalized_raw"))

print("Bronze tables loaded successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC **clean dimension tables**

# COMMAND ----------

df_dim_campaigns_silver = (
    df_dim_campaigns_raw
    .transform(lambda df: cast_if_exists(df, {
        "campaign_sk": "int",
        "start_date_sk": "int",
        "end_date_sk": "int",
        "campaign_budget": "double"
    }))
    .transform(lambda df: trim_if_exists(df, [
        "campaign_id", "campaign_name"
    ]))
    .transform(add_silver_audit_columns)
)

df_dim_customers_silver = (
    df_dim_customers_raw
    .transform(lambda df: cast_if_exists(df, {
        "customer_sk": "int"
    }))
    .transform(lambda df: trim_if_exists(df, [
        "customer_id", "first_name", "last_name", "email",
        "residential_location", "customer_segment"
    ]))
    .transform(add_silver_audit_columns)
)

df_dim_dates_silver = (
    df_dim_dates_raw
    .transform(lambda df: cast_if_exists(df, {
        "date_sk": "int",
        "year": "int",
        "month": "int",
        "day": "int",
        "weekday": "int",
        "quarter": "int"
    }))
    .withColumn("full_date", F.to_date("full_date"))
    .transform(add_silver_audit_columns)
)

df_dim_products_silver = (
    df_dim_products_raw
    .transform(lambda df: cast_if_exists(df, {
        "product_sk": "int"
    }))
    .transform(lambda df: trim_if_exists(df, [
        "product_id", "product_name", "category", "brand", "origin_location"
    ]))
    .transform(add_silver_audit_columns)
)

df_dim_salespersons_silver = (
    df_dim_salespersons_raw
    .transform(lambda df: cast_if_exists(df, {
        "salesperson_sk": "int"
    }))
    .transform(lambda df: trim_if_exists(df, [
        "salesperson_id", "salesperson_name", "salesperson_role"
    ]))
    .transform(add_silver_audit_columns)
)

df_dim_stores_silver = (
    df_dim_stores_raw
    .transform(lambda df: cast_if_exists(df, {
        "store_sk": "int",
        "store_manager_sk": "int"
    }))
    .transform(lambda df: trim_if_exists(df, [
        "store_id", "store_name", "store_type", "store_location"
    ]))
    .transform(add_silver_audit_columns)
)

# COMMAND ----------

# MAGIC %md
# MAGIC **clean fact tables**

# COMMAND ----------

df_fact_sales_normalized_silver = (
    df_fact_sales_normalized_raw
    .transform(lambda df: cast_if_exists(df, {
        "sales_sk": "int",
        "customer_sk": "int",
        "product_sk": "int",
        "store_sk": "int",
        "salesperson_sk": "int",
        "campaign_sk": "int",
        "total_amount": "double"
    }))
    .transform(lambda df: trim_if_exists(df, [
        "sales_id"
    ]))
    .withColumn("sales_date", F.to_timestamp("sales_date"))
    .transform(add_silver_audit_columns)
)

df_fact_sales_denormalized_silver = (
    df_fact_sales_denormalized_raw
    .transform(lambda df: cast_if_exists(df, {
        "sales_sk": "int",
        "customer_sk": "int",
        "product_sk": "int",
        "store_sk": "int",
        "salesperson_sk": "int",
        "campaign_sk": "int",
        "total_amount": "double"
    }))
    .transform(lambda df: trim_if_exists(df, [
        "sales_id", "customer_segment", "category",
        "store_type", "store_location", "campaign_name"
    ]))
    .withColumn("sales_date", F.to_timestamp("sales_date"))
    .transform(add_silver_audit_columns)
)

# COMMAND ----------

# MAGIC %md
# MAGIC **collect Silver DataFrames**

# COMMAND ----------

silver_dfs = {
    "dim_campaigns": df_dim_campaigns_silver,
    "dim_customers": df_dim_customers_silver,
    "dim_dates": df_dim_dates_silver,
    "dim_products": df_dim_products_silver,
    "dim_salespersons": df_dim_salespersons_silver,
    "dim_stores": df_dim_stores_silver,
    "fact_sales_denormalized": df_fact_sales_denormalized_silver,
    "fact_sales_normalized": df_fact_sales_normalized_silver,
}

# COMMAND ----------

# MAGIC %md
# MAGIC **write Silver tables**

# COMMAND ----------

write_results = []

for table_name, df in silver_dfs.items():
    fq_table = silver_table_name(table_name)
    target_path = silver_path(table_name)

    print("=" * 80)
    print(f"Writing Silver table: {fq_table}")
    print(f"Target path: {target_path}")

    try:
        row_count = df.count()
        col_count = len(df.columns)

        (
            df.write
              .format("delta")
              .mode(LOAD_MODE)
              .option("overwriteSchema", "true")
              .save(target_path)
        )

        register_external_delta_table(fq_table, target_path)

        write_results.append({
            "table_name": table_name,
            "row_count": row_count,
            "column_count": col_count,
            "target_path": target_path,
            "status": "SUCCESS",
            "error_message": None
        })

        print(f"Wrote {row_count} rows to {fq_table}")

    except Exception as e:
        write_results.append({
            "table_name": table_name,
            "row_count": None,
            "column_count": None,
            "target_path": target_path,
            "status": "FAILED",
            "error_message": str(e)
        })

        print(f"FAILED for {table_name}")
        print(str(e))
        raise

# COMMAND ----------

# MAGIC %md
# MAGIC **Silver write summary**

# COMMAND ----------

write_results_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
    StructField("column_count", LongType(), True),
    StructField("target_path", StringType(), True),
    StructField("status", StringType(), True),
    StructField("error_message", StringType(), True),
])

df_write_results = spark.createDataFrame(write_results, schema=write_results_schema)
display(df_write_results)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation**

# COMMAND ----------

validation_results = []

for clean_name in silver_dfs.keys():
    fq_table = silver_table_name(clean_name)
    df_tbl = spark.table(fq_table)

    validation_results.append({
        "table_name": fq_table,
        "row_count": df_tbl.count(),
        "column_count": len(df_tbl.columns)
    })

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
    StructField("column_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_results, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample checks**

# COMMAND ----------

sample_tables = [
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_campaigns",
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_customers",
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_dates",
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_products",
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_salespersons",
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.dim_stores",
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.fact_sales_denormalized",
    f"{CATALOG_NAME}.{SILVER_SCHEMA}.fact_sales_normalized",
]

for tbl in sample_tables:
    print("=" * 100)
    print(f"Sample check: {tbl}")
    display(spark.table(tbl).limit(10))