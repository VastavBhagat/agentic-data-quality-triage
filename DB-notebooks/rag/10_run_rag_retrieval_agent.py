# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 10_run_rag_retrieval_agent
# MAGIC **Purpose:**
# MAGIC Retrieve the most relevant RAG context for ranked issues using embedding similarity against the retrieval index.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, LongType,
    DoubleType
)
from datetime import datetime
from openai import AzureOpenAI
import math

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

ISSUES_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.impact_ranked_issues"
INDEX_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_retrieval_index"

RESULTS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_retrieval_results"
SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_retrieval_summary"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
RESULTS_PATH = f"{GOLD_BASE_PATH}/rag_retrieval_results"
SUMMARY_PATH = f"{GOLD_BASE_PATH}/rag_retrieval_summary"

AOAI_ENDPOINT = dbutils.secrets.get("aoai-scope", "aoai-endpoint")
AOAI_API_KEY = dbutils.secrets.get("aoai-scope", "aoai-api-key")
AOAI_EMBEDDING_DEPLOYMENT = dbutils.secrets.get("aoai-scope", "aoaiembedding-deployment-name")
AOAI_API_VERSION = "2024-10-21"

TOP_K = 3
MAX_ISSUES_TO_PROCESS = 5000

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

def dot_product(v1, v2):
    return float(sum(float(a) * float(b) for a, b in zip(v1, v2)))

def l2_norm(values):
    if not values:
        return 0.0
    return float(math.sqrt(sum(float(v) * float(v) for v in values)))

def normalize_vector(values):
    norm = l2_norm(values)
    if norm == 0.0:
        return [float(v) for v in values]
    return [float(v) / norm for v in values]

def cosine_similarity_from_normalized(v1, v2):
    return dot_product(v1, v2)

def build_issue_query(row: dict) -> str:
    parts = [
        f"Issue type: {row.get('issue_type', '')}",
        f"Table: {row.get('table_name', '')}",
        f"Severity: {row.get('severity', '')}",
        f"Impact label: {row.get('impact_label', '')}",
        f"Summary: {row.get('issue_summary', '')}",
        f"Likely root cause: {row.get('likely_root_cause', '')}",
        f"Assigned agent: {row.get('assigned_agent', '')}",
    ]
    return " | ".join([p for p in parts if p.strip()])

def safe_str(x):
    return None if x is None else str(x)

# COMMAND ----------

# MAGIC %md
# MAGIC **initialize Azure OpenAI client**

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
# MAGIC **embedding test**

# COMMAND ----------

test_embedding = client.embeddings.create(
    model=AOAI_EMBEDDING_DEPLOYMENT,
    input=["test retrieval query"]
)

print("Test embedding length:", len(test_embedding.data[0].embedding))

# COMMAND ----------

# MAGIC %md
# MAGIC **read ranked issues and retrieval index**

# COMMAND ----------

df_issues = spark.table(ISSUES_TBL).limit(MAX_ISSUES_TO_PROCESS)
df_index = spark.table(INDEX_TBL)

print("Ranked issue rows:", df_issues.count())
print("Retrieval index rows:", df_index.count())

display(df_issues.limit(10))
display(df_index.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC **collect data for retrieval**

# COMMAND ----------

issue_rows = [r.asDict(recursive=True) for r in df_issues.collect()]
index_rows = [r.asDict(recursive=True) for r in df_index.collect()]

print("Issues collected:", len(issue_rows))
print("Index rows collected:", len(index_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **run retrieval**

# COMMAND ----------

retrieval_rows = []

for row in issue_rows:
    query_text = build_issue_query(row)

    embedding_response = client.embeddings.create(
        model=AOAI_EMBEDDING_DEPLOYMENT,
        input=[query_text]
    )

    query_vector = normalize_vector(embedding_response.data[0].embedding)

    scored_chunks = []
    for idx_row in index_rows:
        chunk_vector = idx_row["embedding_vector_normalized"]
        score = cosine_similarity_from_normalized(query_vector, chunk_vector)

        scored_chunks.append({
            "score": float(score),
            "chunk_row": idx_row
        })

    top_matches = sorted(scored_chunks, key=lambda x: x["score"], reverse=True)[:TOP_K]

    for rank, match in enumerate(top_matches, start=1):
        chunk = match["chunk_row"]

        retrieval_rows.append({
            "rank_position": row.get("rank_position"),
            "sales_sk": row.get("sales_sk"),
            "sales_id": safe_str(row.get("sales_id")),
            "issue_type": safe_str(row.get("issue_type")),
            "table_name": safe_str(row.get("table_name")),
            "severity": safe_str(row.get("severity")),
            "impact_score": row.get("impact_score"),
            "impact_label": safe_str(row.get("impact_label")),
            "assigned_agent": safe_str(row.get("assigned_agent")),
            "issue_summary": safe_str(row.get("issue_summary")),
            "likely_root_cause": safe_str(row.get("likely_root_cause")),
            "retrieval_query": query_text,
            "retrieved_chunk_id": safe_str(chunk.get("chunk_id")),
            "retrieved_doc_id": safe_str(chunk.get("doc_id")),
            "retrieved_doc_category": safe_str(chunk.get("doc_category")),
            "retrieved_doc_title": safe_str(chunk.get("doc_title")),
            "retrieved_chunk_text": safe_str(chunk.get("chunk_text")),
            "retrieval_rank": rank,
            "similarity_score": round(float(match["score"]), 6),
            "_retrieved_at_utc": datetime.utcnow().isoformat(),
            "_retrieval_run_ts": RUN_TS,
        })

print("Retrieval completed.")
print("Retrieved rows:", len(retrieval_rows))

# COMMAND ----------

# MAGIC %md
# MAGIC **create retrieval results DataFrame**

# COMMAND ----------

results_schema = StructType([
    StructField("rank_position", IntegerType(), True),
    StructField("sales_sk", LongType(), True),
    StructField("sales_id", StringType(), True),
    StructField("issue_type", StringType(), True),
    StructField("table_name", StringType(), True),
    StructField("severity", StringType(), True),
    StructField("impact_score", DoubleType(), True),
    StructField("impact_label", StringType(), True),
    StructField("assigned_agent", StringType(), True),
    StructField("issue_summary", StringType(), True),
    StructField("likely_root_cause", StringType(), True),
    StructField("retrieval_query", StringType(), True),
    StructField("retrieved_chunk_id", StringType(), True),
    StructField("retrieved_doc_id", StringType(), True),
    StructField("retrieved_doc_category", StringType(), True),
    StructField("retrieved_doc_title", StringType(), True),
    StructField("retrieved_chunk_text", StringType(), True),
    StructField("retrieval_rank", IntegerType(), True),
    StructField("similarity_score", DoubleType(), True),
    StructField("_retrieved_at_utc", StringType(), True),
    StructField("_retrieval_run_ts", StringType(), True),
])

df_results = spark.createDataFrame(retrieval_rows, schema=results_schema)
display(df_results.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **create retrieval summary**

# COMMAND ----------

df_summary = (
    df_results
    .groupBy("retrieved_doc_category", "retrieval_rank")
    .agg(
        F.count("*").alias("retrieval_count"),
        F.avg("similarity_score").alias("avg_similarity_score"),
        F.max("similarity_score").alias("max_similarity_score")
    )
    .withColumn("avg_similarity_score", F.round(F.col("avg_similarity_score"), 6))
    .withColumn("max_similarity_score", F.round(F.col("max_similarity_score"), 6))
    .orderBy("retrieval_rank", "retrieved_doc_category")
    .withColumn("_summary_created_at_utc", F.current_timestamp())
    .withColumn("_summary_run_ts", F.lit(RUN_TS))
)

display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **write retrieval results**

# COMMAND ----------

(
    df_results.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(RESULTS_PATH)
)

register_external_delta_table(RESULTS_TBL, RESULTS_PATH)

print("RAG retrieval results written successfully:")
print(RESULTS_TBL, "->", RESULTS_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write retrieval summary**

# COMMAND ----------

(
    df_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SUMMARY_PATH)
)

register_external_delta_table(SUMMARY_TBL, SUMMARY_PATH)

print("RAG retrieval summary written successfully:")
print(SUMMARY_TBL, "->", SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("rag_retrieval_results", spark.table(RESULTS_TBL).count()),
    ("rag_retrieval_summary", spark.table(SUMMARY_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **retrieval counts**

# COMMAND ----------

display(
    spark.table(RESULTS_TBL)
         .groupBy("retrieval_rank", "retrieved_doc_category")
         .agg(
             F.count("*").alias("retrieval_count"),
             F.avg("similarity_score").alias("avg_similarity_score")
         )
         .withColumn("avg_similarity_score", F.round(F.col("avg_similarity_score"), 6))
         .orderBy("retrieval_rank", "retrieved_doc_category")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample retrieved context**

# COMMAND ----------

display(
    spark.table(RESULTS_TBL)
         .select(
             "rank_position",
             "sales_id",
             "issue_type",
             "impact_label",
             "retrieval_rank",
             "retrieved_doc_category",
             "retrieved_doc_title",
             "similarity_score",
             "retrieved_chunk_text"
         )
         .orderBy("rank_position", "retrieval_rank")
         .limit(30)
)