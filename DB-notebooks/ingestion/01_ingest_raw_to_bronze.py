# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 01_ingest_raw_to_bronze
# MAGIC **Purpose:**
# MAGIC Ingest raw retail CSV files from ADLS into Bronze Delta tables and register them as external Unity Catalog tables.
# MAGIC
# MAGIC **Inputs:**
# MAGIC ADLS raw CSV files
# MAGIC
# MAGIC **Outputs:**
# MAGIC dq_catalog.bronze.* external Delta tables

# COMMAND ----------

# MAGIC %md
# MAGIC **Imports**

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

RAW_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/bronze/retail_store_star_schema/retail_store_data"
BRONZE_DELTA_BASE = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/bronze"

LOAD_MODE = "overwrite"
RUN_TS = datetime.utcnow().isoformat()

SOURCE_FILES = [
    {"file_name": "dim_campaigns.csv",           "table_name": "dim_campaigns_raw"},
    {"file_name": "dim_customers.csv",           "table_name": "dim_customers_raw"},
    {"file_name": "dim_dates.csv",               "table_name": "dim_dates_raw"},
    {"file_name": "dim_products.csv",            "table_name": "dim_products_raw"},
    {"file_name": "dim_salespersons.csv",        "table_name": "dim_salespersons_raw"},
    {"file_name": "dim_stores.csv",              "table_name": "dim_stores_raw"},
    {"file_name": "fact_sales_denormalized.csv", "table_name": "fact_sales_denormalized_raw"},
    {"file_name": "fact_sales_normalized.csv",   "table_name": "fact_sales_normalized_raw"},
]

# COMMAND ----------

# MAGIC %md
# MAGIC **helper functions**

# COMMAND ----------

def fully_qualified_table(schema_name: str, table_name: str) -> str:
    return f"{CATALOG_NAME}.{schema_name}.{table_name}"

def delta_path(base_path: str, table_name: str) -> str:
    return f"{base_path}/{table_name}"

def add_audit_columns(df):
    return (
        df.withColumn("_ingested_at_utc", F.current_timestamp())
          .withColumn("_source_file", F.col("_metadata.file_path"))
          .withColumn("_ingestion_run_ts", F.lit(RUN_TS))
    )

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

# COMMAND ----------

# MAGIC %md
# MAGIC **create schema**

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{BRONZE_SCHEMA}")
print(f"Schema ready: {CATALOG_NAME}.{BRONZE_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC **ingest raw files into Bronze**

# COMMAND ----------

load_results = []

for src in SOURCE_FILES:
    file_name = src["file_name"]
    table_name = src["table_name"]

    source_path = f"{RAW_BASE_PATH}/{file_name}"
    target_path = delta_path(BRONZE_DELTA_BASE, table_name)
    fq_table = fully_qualified_table(BRONZE_SCHEMA, table_name)

    print("=" * 80)
    print(f"Ingesting: {file_name}")
    print(f"Source path : {source_path}")
    print(f"Target path : {target_path}")
    print(f"Target table: {fq_table}")

    try:
        df_raw = (
            spark.read
                 .option("header", True)
                 .option("inferSchema", True)
                 .csv(source_path)
        )

        row_count = df_raw.count()
        col_count = len(df_raw.columns)

        df_bronze = add_audit_columns(df_raw)

        (
            df_bronze.write
                     .format("delta")
                     .mode(LOAD_MODE)
                     .option("overwriteSchema", "true")
                     .save(target_path)
        )

        register_external_delta_table(fq_table, target_path)

        load_results.append({
            "file_name": file_name,
            "table_name": table_name,
            "row_count": row_count,
            "column_count": col_count,
            "target_path": target_path,
            "status": "SUCCESS",
            "error_message": None
        })

        print(f"Loaded {row_count} rows into {fq_table}")

    except Exception as e:
        load_results.append({
            "file_name": file_name,
            "table_name": table_name,
            "row_count": None,
            "column_count": None,
            "target_path": target_path,
            "status": "FAILED",
            "error_message": str(e)
        })

        print(f"FAILED for {file_name}")
        print(str(e))
        raise

# COMMAND ----------

# MAGIC %md
# MAGIC **load summary**

# COMMAND ----------

load_results_schema = StructType([
    StructField("file_name", StringType(), True),
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
    StructField("column_count", LongType(), True),
    StructField("target_path", StringType(), True),
    StructField("status", StringType(), True),
    StructField("error_message", StringType(), True),
])

df_load_results = spark.createDataFrame(load_results, schema=load_results_schema)
display(df_load_results)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation**

# COMMAND ----------

validation_results = []

for src in SOURCE_FILES:
    table_name = src["table_name"]
    fq_table = fully_qualified_table(BRONZE_SCHEMA, table_name)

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
# MAGIC **sample data check**

# COMMAND ----------

display(spark.table(f"{CATALOG_NAME}.{BRONZE_SCHEMA}.fact_sales_normalized_raw").limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **final run summary**

# COMMAND ----------

print("Bronze ingestion completed successfully.")
print(f"Run timestamp (UTC): {RUN_TS}")
print(f"Tables loaded: {len(SOURCE_FILES)}")