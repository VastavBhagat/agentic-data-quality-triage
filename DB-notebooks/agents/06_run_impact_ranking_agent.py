# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 06_run_impact_ranking_agent
# MAGIC **Purpose:**
# MAGIC Rank reviewed issues by likely business impact using deterministic impact scoring logic for downstream recommendation and reporting stages.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType, DoubleType
from pyspark.sql import Window
from datetime import datetime

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

INPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.summary_rootcause_reports"

OUTPUT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.impact_ranked_issues"
SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.impact_rank_summary"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
OUTPUT_PATH = f"{GOLD_BASE_PATH}/impact_ranked_issues"
SUMMARY_PATH = f"{GOLD_BASE_PATH}/impact_rank_summary"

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

# COMMAND ----------

# MAGIC %md
# MAGIC **read input**

# COMMAND ----------

df_input = spark.table(INPUT_TBL)

print("Input rows:", df_input.count())
display(df_input.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **define scoring rules**

# COMMAND ----------

df_scored = (
    df_input
    # severity score
    .withColumn(
        "severity_score",
        F.when(F.col("severity") == "high", F.lit(5.0))
         .when(F.col("severity") == "medium", F.lit(3.0))
         .when(F.col("severity") == "low", F.lit(1.0))
         .otherwise(F.lit(1.0))
    )
    # affected-record score
    .withColumn(
        "volume_score",
        F.when(F.col("affected_records") >= 50, F.lit(5.0))
         .when(F.col("affected_records") >= 20, F.lit(4.0))
         .when(F.col("affected_records") >= 10, F.lit(3.0))
         .when(F.col("affected_records") >= 5, F.lit(2.0))
         .otherwise(F.lit(1.0))
    )
    # issue-type sensitivity
    .withColumn(
        "issue_type_score",
        F.when(F.col("issue_type").isin(
            "revenue_anomaly_detected",
            "transaction_volume_anomaly_detected",
            "business_rule_violation_detected",
            "duplicate_transaction_detected"
        ), F.lit(5.0))
         .when(F.col("issue_type").isin(
            "missing_dimension_reference_detected",
            "join_explosion_indicator_detected",
            "timestamp_date_issue_detected"
        ), F.lit(4.0))
         .when(F.col("issue_type").isin(
            "missing_business_attribute_detected",
            "gradual_quality_degradation_detected"
        ), F.lit(3.0))
         .otherwise(F.lit(2.0))
    )
    # table criticality
    .withColumn(
        "table_score",
        F.when(F.col("table_name") == "fact_sales_normalized_final_injected", F.lit(5.0))
         .when(F.col("table_name") == "fact_sales_denormalized_final_injected", F.lit(4.0))
         .otherwise(F.lit(2.0))
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC **calculate final impact score**

# COMMAND ----------

df_ranked = (
    df_scored
    .withColumn(
        "impact_score",
        (
            F.col("severity_score") * F.lit(0.35) +
            F.col("volume_score") * F.lit(0.20) +
            F.col("issue_type_score") * F.lit(0.30) +
            F.col("table_score") * F.lit(0.15)
        )
    )
    .withColumn("impact_score", F.round(F.col("impact_score"), 3))
    .withColumn(
        "impact_label",
        F.when(F.col("impact_score") >= 4.5, F.lit("critical"))
         .when(F.col("impact_score") >= 3.7, F.lit("high"))
         .when(F.col("impact_score") >= 2.8, F.lit("medium"))
         .otherwise(F.lit("low"))
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC **assign rank positions**

# COMMAND ----------

ranking_window = Window.orderBy(
    F.col("impact_score").desc(),
    F.col("affected_records").desc(),
    F.col("severity_score").desc(),
    F.col("issue_type").asc()
)

df_ranked = (
    df_ranked
    .withColumn("rank_position", F.row_number().over(ranking_window))
    .withColumn("_impact_ranked_at_utc", F.current_timestamp())
    .withColumn("_impact_rank_run_ts", F.lit(RUN_TS))
)

display(df_ranked.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **create rank summary**

# COMMAND ----------

df_rank_summary = (
    df_ranked
    .groupBy("impact_label", "severity", "assigned_agent")
    .agg(
        F.count("*").alias("issue_count"),
        F.avg("impact_score").alias("avg_impact_score"),
        F.max("impact_score").alias("max_impact_score")
    )
    .withColumn("avg_impact_score", F.round(F.col("avg_impact_score"), 3))
    .withColumn("max_impact_score", F.round(F.col("max_impact_score"), 3))
    .orderBy("impact_label", "severity", "assigned_agent")
    .withColumn("_summary_created_at_utc", F.current_timestamp())
    .withColumn("_summary_run_ts", F.lit(RUN_TS))
)

display(df_rank_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **write ranked output**

# COMMAND ----------

(
    df_ranked.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
)

register_external_delta_table(OUTPUT_TBL, OUTPUT_PATH)

print("Impact ranked output written successfully:")
print(OUTPUT_TBL, "->", OUTPUT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write summary output**

# COMMAND ----------

(
    df_rank_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SUMMARY_PATH)
)

register_external_delta_table(SUMMARY_TBL, SUMMARY_PATH)

print("Impact rank summary written successfully:")
print(SUMMARY_TBL, "->", SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

summary_rows = [
    ("impact_ranked_issues", spark.table(OUTPUT_TBL).count()),
    ("impact_rank_summary", spark.table(SUMMARY_TBL).count()),
]

summary_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation_summary = spark.createDataFrame(summary_rows, schema=summary_schema)
display(df_validation_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **ranking distribution**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .groupBy("impact_label", "severity")
         .agg(
             F.count("*").alias("issue_count"),
             F.min("rank_position").alias("best_rank"),
             F.max("rank_position").alias("worst_rank")
         )
         .orderBy("impact_label", "severity")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **sample ranked issues**

# COMMAND ----------

display(
    spark.table(OUTPUT_TBL)
         .select(
             "rank_position",
             "sales_id",
             "issue_type",
             "table_name",
             "severity",
             "affected_records",
             "impact_score",
             "impact_label",
             "issue_summary",
             "likely_root_cause"
         )
         .orderBy("rank_position")
         .limit(25)
)