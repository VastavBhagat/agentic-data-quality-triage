# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 08_chunk_rag_documents
# MAGIC **Purpose:**
# MAGIC Split governed RAG source documents into retrieval-ready chunks.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, BooleanType, IntegerType, LongType
from datetime import datetime
import re

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

INPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_document_source"

OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_document_chunks"
OUTPUT_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold/rag_document_chunks"

# Chunking configuration
MAX_WORDS_PER_CHUNK = 80
CHUNK_OVERLAP_WORDS = 15
MIN_CHUNK_WORDS = 15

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

def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    # rough estimate good enough for chunk metadata
    return int(len(text.split()) * 1.3)

def chunk_text(text: str, max_words: int, overlap_words: int, min_words: int):
    text = normalize_text(text)
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0
    chunk_index = 1

    while start < len(words):
        end = min(start + max_words, len(words))
        chunk_words = words[start:end]

        if len(chunk_words) >= min_words or (start == 0 and len(chunk_words) > 0):
            chunk_text_value = " ".join(chunk_words).strip()
            chunks.append({
                "chunk_index": chunk_index,
                "chunk_text": chunk_text_value,
                "chunk_word_count": len(chunk_words),
                "chunk_token_estimate": estimate_token_count(chunk_text_value),
            })
            chunk_index += 1

        if end == len(words):
            break

        start = max(end - overlap_words, start + 1)

    return chunks

# COMMAND ----------

# MAGIC %md
# MAGIC **read document source**

# COMMAND ----------

df_docs = spark.table(INPUT_TBL)

print("Input document rows:", df_docs.count())
display(df_docs.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **collect documents for chunking**

# COMMAND ----------

doc_rows = [r.asDict(recursive=True) for r in df_docs.collect()]
print("Documents collected for chunking:", len(doc_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **build chunks**

# COMMAND ----------

chunk_rows = []

for row in doc_rows:
    doc_id = row.get("doc_id")
    doc_text = row.get("doc_text")

    chunks = chunk_text(
        text=doc_text,
        max_words=MAX_WORDS_PER_CHUNK,
        overlap_words=CHUNK_OVERLAP_WORDS,
        min_words=MIN_CHUNK_WORDS
    )

    for chunk in chunks:
        chunk_rows.append({
            "chunk_id": f"{doc_id}_CHUNK_{chunk['chunk_index']:03d}",
            "doc_id": row.get("doc_id"),
            "file_name": row.get("file_name"),
            "file_path": row.get("file_path"),
            "doc_category": row.get("doc_category"),
            "doc_source_system": row.get("doc_source_system"),
            "doc_title": row.get("doc_title"),
            "doc_owner": row.get("doc_owner"),
            "doc_status": row.get("doc_status"),
            "doc_version": row.get("doc_version"),
            "doc_created_date": row.get("doc_created_date"),
            "doc_updated_date": row.get("doc_updated_date"),
            "is_active": row.get("is_active"),
            "chunk_index": chunk["chunk_index"],
            "chunk_text": chunk["chunk_text"],
            "chunk_word_count": chunk["chunk_word_count"],
            "chunk_token_estimate": chunk["chunk_token_estimate"],
        })

print("Total chunks created:", len(chunk_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **create chunk DataFrame**

# COMMAND ----------

chunk_schema = StructType([
    StructField("chunk_id", StringType(), True),
    StructField("doc_id", StringType(), True),
    StructField("file_name", StringType(), True),
    StructField("file_path", StringType(), True),
    StructField("doc_category", StringType(), True),
    StructField("doc_source_system", StringType(), True),
    StructField("doc_title", StringType(), True),
    StructField("doc_owner", StringType(), True),
    StructField("doc_status", StringType(), True),
    StructField("doc_version", StringType(), True),
    StructField("doc_created_date", StringType(), True),
    StructField("doc_updated_date", StringType(), True),
    StructField("is_active", BooleanType(), True),
    StructField("chunk_index", IntegerType(), True),
    StructField("chunk_text", StringType(), True),
    StructField("chunk_word_count", IntegerType(), True),
    StructField("chunk_token_estimate", IntegerType(), True),
])

df_chunks = spark.createDataFrame(chunk_rows, schema=chunk_schema)
display(df_chunks.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **add chunk audit metadata**

# COMMAND ----------

df_chunks_final = (
    df_chunks
    .withColumn("_rag_chunk_created_at_utc", F.current_timestamp())
    .withColumn("_rag_chunk_run_ts", F.lit(RUN_TS))
)

# COMMAND ----------

# MAGIC %md
# MAGIC **write output**

# COMMAND ----------

(
    df_chunks_final.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)

print("RAG chunk table written successfully:")
print(OUTPUT_TBL, "->", OUTPUT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **summary**

# COMMAND ----------

summary_rows = [
    ("rag_document_chunks", spark.table(OUTPUT_TBL).count())
]

summary_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_summary = spark.createDataFrame(summary_rows, schema=summary_schema)
display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **chunk counts by category**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .groupBy("doc_category")
         .agg(
             F.count("*").alias("chunk_count"),
             F.countDistinct("doc_id").alias("document_count"),
             F.avg("chunk_word_count").alias("avg_chunk_words")
         )
         .withColumn("avg_chunk_words", F.round(F.col("avg_chunk_words"), 2))
         .orderBy("doc_category")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **chunk counts by document**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .groupBy("doc_id", "doc_title")
         .agg(
             F.count("*").alias("chunk_count"),
             F.sum("chunk_word_count").alias("total_chunk_words")
         )
         .orderBy("doc_id")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample chunk check**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .select(
             "chunk_id",
             "doc_id",
             "doc_category",
             "doc_title",
             "chunk_index",
             "chunk_word_count",
             "chunk_token_estimate",
             "chunk_text"
         )
         .orderBy("doc_id", "chunk_index")
         .limit(25)
)