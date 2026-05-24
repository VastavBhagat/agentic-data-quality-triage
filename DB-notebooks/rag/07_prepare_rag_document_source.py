# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 07_prepare_rag_document_source
# MAGIC **Purpose:**
# MAGIC Read structured RAG metadata and separate source documents from ADLS and create a governed document source table for downstream chunking.
# MAGIC
# MAGIC **Inputs:**
# MAGIC abfss://datalake@ilabadlsgen2.dfs.core.windows.net/rag_source/rag_document_metadata.csv
# MAGIC abfss://datalake@ilabadlsgen2.dfs.core.windows.net/rag_source/*.txt

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, BooleanType, LongType
from datetime import datetime

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

RAG_SOURCE_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/rag_source"
METADATA_PATH = f"{RAG_SOURCE_BASE_PATH}/rag_document_metadata.csv"

OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_document_source"
OUTPUT_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold/rag_document_source"

# COMMAND ----------

# MAGIC %md
# MAGIC **helper**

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
# MAGIC **read metadata CSV**

# COMMAND ----------

df_metadata = (
    spark.read
         .option("header", True)
         .option("inferSchema", True)
         .csv(METADATA_PATH)
)

display(df_metadata)
print("Metadata rows:", df_metadata.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **validate required metadata columns**

# COMMAND ----------

required_cols = [
    "doc_id",
    "file_name",
    "doc_category",
    "doc_source_system",
    "doc_title",
    "doc_owner",
    "doc_status",
    "doc_version",
    "doc_created_date",
    "doc_updated_date",
    "is_active",
]

missing_cols = [c for c in required_cols if c not in df_metadata.columns]

if missing_cols:
    raise ValueError(f"Missing required metadata columns: {missing_cols}")

print("Metadata schema validation passed.")

# COMMAND ----------

# MAGIC %md
# MAGIC **load text documents from ADLS**

# COMMAND ----------

metadata_rows = [r.asDict(recursive=True) for r in df_metadata.collect()]

loaded_docs = []

for row in metadata_rows:
    file_name = row["file_name"]
    file_path = f"{RAG_SOURCE_BASE_PATH}/{file_name}"

    df_text = spark.read.text(file_path)

    text_lines = [r["value"] for r in df_text.collect()]
    doc_text = "\n".join(text_lines).strip()

    if not doc_text:
        raise ValueError(f"Could not read document or document was empty: {file_path}")

    loaded_docs.append({
        **row,
        "file_path": file_path,
        "doc_text": doc_text
    })

print(f"Loaded {len(loaded_docs)} RAG source documents.")

# COMMAND ----------

# MAGIC %md
# MAGIC **create document source DataFrame**

# COMMAND ----------

doc_schema = StructType([
    StructField("doc_id", StringType(), True),
    StructField("file_name", StringType(), True),
    StructField("doc_category", StringType(), True),
    StructField("doc_source_system", StringType(), True),
    StructField("doc_title", StringType(), True),
    StructField("doc_owner", StringType(), True),
    StructField("doc_status", StringType(), True),
    StructField("doc_version", StringType(), True),
    StructField("doc_created_date", StringType(), True),
    StructField("doc_updated_date", StringType(), True),
    StructField("is_active", BooleanType(), True),
    StructField("file_path", StringType(), True),
    StructField("doc_text", StringType(), True),
])

df_docs = spark.createDataFrame(loaded_docs, schema=doc_schema)
display(df_docs)

# COMMAND ----------

# MAGIC %md
# MAGIC **add metadata columns**

# COMMAND ----------

df_docs_final = (
    df_docs
    .withColumn("doc_text_length", F.length("doc_text"))
    .withColumn("_rag_doc_created_at_utc", F.current_timestamp())
    .withColumn("_rag_doc_run_ts", F.lit(RUN_TS))
)

# COMMAND ----------

# MAGIC %md
# MAGIC **write output**

# COMMAND ----------

(
    df_docs_final.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)

print("RAG document source table written successfully:")
print(OUTPUT_TBL, "->", OUTPUT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **summary**

# COMMAND ----------

summary_rows = [
    ("rag_document_source", spark.table(OUTPUT_TBL).count())
]

summary_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_summary = spark.createDataFrame(summary_rows, schema=summary_schema)
display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **counts by category and source**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .groupBy("doc_category", "doc_source_system")
         .count()
         .orderBy("doc_category", "doc_source_system")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample document source check**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .select(
             "doc_id",
             "file_name",
             "doc_category",
             "doc_source_system",
             "doc_title",
             "doc_owner",
             "doc_status",
             "doc_version",
             "is_active",
             "doc_text"
         )
         .limit(20)
)