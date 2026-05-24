# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 09_create_embeddings_and_retrieval_index
# MAGIC Purpose:
# MAGIC Generate embeddings for RAG document chunks and create a retrieval-ready index.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, LongType,
    ArrayType, DoubleType
)
from datetime import datetime
from openai import AzureOpenAI
import math

# COMMAND ----------

# MAGIC %md
# MAGIC config

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

INPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_document_chunks"

EMBEDDINGS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_chunk_embeddings"
INDEX_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_retrieval_index"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
EMBEDDINGS_PATH = f"{GOLD_BASE_PATH}/rag_chunk_embeddings"
INDEX_PATH = f"{GOLD_BASE_PATH}/rag_retrieval_index"

# Azure OpenAI
AOAI_ENDPOINT = dbutils.secrets.get("aoai-scope", "aoai-endpoint")
AOAI_API_KEY = dbutils.secrets.get("aoai-scope", "aoai-api-key")

# Use your online embedding deployment name here
AOAI_EMBEDDING_DEPLOYMENT = dbutils.secrets.get("aoai-scope", "aoaiembedding-deployment-name")

AOAI_API_VERSION = "2024-10-21"

MAX_ROWS_TO_PROCESS = 5000
BATCH_SIZE = 20

# COMMAND ----------

# MAGIC %md
# MAGIC helper functions

# COMMAND ----------

def register_external_delta_table(fq_table_name: str, table_path: str):
    spark.sql(f"DROP TABLE IF EXISTS {fq_table_name}")
    spark.sql(f"""
        CREATE TABLE {fq_table_name}
        USING DELTA
        LOCATION '{table_path}'
    """)

def l2_norm(values):
    if not values:
        return 0.0
    return float(math.sqrt(sum(float(v) * float(v) for v in values)))

def normalize_vector(values):
    norm = l2_norm(values)
    if norm == 0.0:
        return [float(v) for v in values]
    return [float(v) / norm for v in values]

# COMMAND ----------

# MAGIC %md
# MAGIC initialize Azure OpenAI client

# COMMAND ----------

client = AzureOpenAI(
    azure_endpoint=AOAI_ENDPOINT,
    api_key=AOAI_API_KEY,
    api_version=AOAI_API_VERSION,
)

print("Azure OpenAI client initialized.")
print("Embedding deployment:", AOAI_EMBEDDING_DEPLOYMENT)
print("API version:", AOAI_API_VERSION)

# COMMAND ----------

# MAGIC %md
# MAGIC optional embedding connectivity test

# COMMAND ----------

test_embedding = client.embeddings.create(
    model=AOAI_EMBEDDING_DEPLOYMENT,
    input=["test embedding request"]
)

print("Test embedding length:", len(test_embedding.data[0].embedding))

# COMMAND ----------

# MAGIC %md
# MAGIC read chunk input

# COMMAND ----------

df_chunks = spark.table(INPUT_TBL).limit(MAX_ROWS_TO_PROCESS)

print("Input chunk rows:", df_chunks.count())
display(df_chunks.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC collect chunks for embedding

# COMMAND ----------

chunk_rows = [r.asDict(recursive=True) for r in df_chunks.collect()]
print("Chunks collected for embedding:", len(chunk_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC generate embeddings in batches

# COMMAND ----------

embedding_rows = []

for i in range(0, len(chunk_rows), BATCH_SIZE):
    batch = chunk_rows[i:i + BATCH_SIZE]
    batch_inputs = [row["chunk_text"] for row in batch]

    response = client.embeddings.create(
        model=AOAI_EMBEDDING_DEPLOYMENT,
        input=batch_inputs
    )

    for row, item in zip(batch, response.data):
        raw_vector = [float(v) for v in item.embedding]
        norm_vector = normalize_vector(raw_vector)

        embedding_rows.append({
            "chunk_id": row.get("chunk_id"),
            "doc_id": row.get("doc_id"),
            "doc_category": row.get("doc_category"),
            "doc_source_system": row.get("doc_source_system"),
            "doc_title": row.get("doc_title"),
            "chunk_index": row.get("chunk_index"),
            "chunk_text": row.get("chunk_text"),
            "chunk_word_count": row.get("chunk_word_count"),
            "chunk_token_estimate": row.get("chunk_token_estimate"),
            "embedding_model": AOAI_EMBEDDING_DEPLOYMENT,
            "embedding_vector": raw_vector,
            "embedding_vector_normalized": norm_vector,
            "embedding_dimension": len(raw_vector),
            "_embedded_at_utc": datetime.utcnow().isoformat(),
            "_embedding_run_ts": RUN_TS,
        })

print("Embedding generation completed.")
print("Embedding rows:", len(embedding_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC create embeddings DataFrame

# COMMAND ----------

embedding_schema = StructType([
    StructField("chunk_id", StringType(), True),
    StructField("doc_id", StringType(), True),
    StructField("doc_category", StringType(), True),
    StructField("doc_source_system", StringType(), True),
    StructField("doc_title", StringType(), True),
    StructField("chunk_index", IntegerType(), True),
    StructField("chunk_text", StringType(), True),
    StructField("chunk_word_count", IntegerType(), True),
    StructField("chunk_token_estimate", IntegerType(), True),
    StructField("embedding_model", StringType(), True),
    StructField("embedding_vector", ArrayType(DoubleType()), True),
    StructField("embedding_vector_normalized", ArrayType(DoubleType()), True),
    StructField("embedding_dimension", IntegerType(), True),
    StructField("_embedded_at_utc", StringType(), True),
    StructField("_embedding_run_ts", StringType(), True),
])

df_embeddings = spark.createDataFrame(embedding_rows, schema=embedding_schema)
display(df_embeddings.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC create retrieval index view/table

# COMMAND ----------

df_retrieval_index = (
    df_embeddings
    .select(
        "chunk_id",
        "doc_id",
        "doc_category",
        "doc_source_system",
        "doc_title",
        "chunk_index",
        "chunk_text",
        "chunk_word_count",
        "chunk_token_estimate",
        "embedding_model",
        "embedding_vector_normalized",
        "embedding_dimension",
        "_embedded_at_utc",
        "_embedding_run_ts"
    )
    .withColumn("_retrieval_index_created_at_utc", F.current_timestamp())
    .withColumn("_retrieval_index_run_ts", F.lit(RUN_TS))
)

display(df_retrieval_index.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC write embeddings output

# COMMAND ----------

(
    df_embeddings.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(EMBEDDINGS_PATH)
)

register_external_delta_table(EMBEDDINGS_TBL, EMBEDDINGS_PATH)

print("Embedding table written successfully:")
print(EMBEDDINGS_TBL, "->", EMBEDDINGS_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC write retrieval index output

# COMMAND ----------

(
    df_retrieval_index.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(INDEX_PATH)
)

register_external_delta_table(INDEX_TBL, INDEX_PATH)

print("Retrieval index table written successfully:")
print(INDEX_TBL, "->", INDEX_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC validation summary

# COMMAND ----------

summary_rows = [
    ("rag_chunk_embeddings", spark.table(EMBEDDINGS_TBL).count()),
    ("rag_retrieval_index", spark.table(INDEX_TBL).count()),
]

summary_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_summary = spark.createDataFrame(summary_rows, schema=summary_schema)
display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC embedding/index counts

# COMMAND ----------

display(
    spark.table(INDEX_TBL)
         .groupBy("doc_category", "embedding_model", "embedding_dimension")
         .count()
         .orderBy("doc_category")
)

# COMMAND ----------

# MAGIC %md
# MAGIC sample retrieval-index rows

# COMMAND ----------

display(
    spark.table(INDEX_TBL)
         .select(
             "chunk_id",
             "doc_id",
             "doc_category",
             "doc_title",
             "chunk_index",
             "chunk_word_count",
             "embedding_model",
             "embedding_dimension"
         )
         .orderBy("doc_id", "chunk_index")
         .limit(25)
)