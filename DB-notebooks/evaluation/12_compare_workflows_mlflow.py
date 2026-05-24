# Databricks notebook source
# MAGIC %md
# MAGIC # Notebook: 12_compare_workflows_mlflow
# MAGIC Purpose:
# MAGIC Compare baseline, multi-agent, and multi-agent + RAG workflows, log workflow metrics to MLflow, score the workflows, and select the best workflow for LangGraph production orchestration.

# COMMAND ----------

# MAGIC %md
# MAGIC **imports**

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType, DoubleType, BooleanType
from datetime import datetime
import mlflow

# COMMAND ----------

# MAGIC %md
# MAGIC **config**

# COMMAND ----------

CATALOG_NAME = "dq_catalog"
GOLD_SCHEMA = "gold"

RUN_TS = datetime.utcnow().isoformat()
LOAD_MODE = "overwrite"

BASELINE_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.issues_detected"
MULTI_AGENT_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.final_issue_reports_multi_agent"
MULTI_AGENT_RAG_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.final_issue_reports_multi_agent_rag"

GT_RECORD_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.gt_record_level_issues"
GT_PROMO_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.gt_promotion_issues"
GT_METRIC_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.gt_metric_issues"

SUMMARY_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.workflow_comparison_summary"
DETAILED_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.workflow_comparison_detailed"
SELECTION_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.workflow_selection_summary"
GT_EVAL_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.workflow_groundtruth_evaluation"

GOLD_BASE_PATH = "abfss://datalake@ilabadlsgen2.dfs.core.windows.net/gold"
SUMMARY_PATH = f"{GOLD_BASE_PATH}/workflow_comparison_summary"
DETAILED_PATH = f"{GOLD_BASE_PATH}/workflow_comparison_detailed"
SELECTION_PATH = f"{GOLD_BASE_PATH}/workflow_selection_summary"
GT_EVAL_PATH = f"{GOLD_BASE_PATH}/workflow_groundtruth_evaluation"

MLFLOW_EXPERIMENT_PATH = "/Shared/agentic_workflows_data_quality_triage"

# Weights for final workflow selection
WEIGHT_DETECTION_COVERAGE = 0.25
WEIGHT_PRIORITIZATION = 0.20
WEIGHT_EXPLANATION = 0.20
WEIGHT_GROUNDEDNESS = 0.15
WEIGHT_EFFICIENCY = 0.10
WEIGHT_ENGINEER_USABILITY = 0.10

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

def safe_avg(numerator, denominator):
    if denominator in (0, None):
        return 0.0
    return float(numerator) / float(denominator)

def clamp_score(value, low=1.0, high=5.0):
    return float(max(low, min(high, value)))

def normalize_gt_issue_family(col_expr):
    return (
        F.when(col_expr == "duplicate_transaction_replay", F.lit("duplicate_transaction"))
         .when(col_expr == "missing_dimension_reference", F.lit("missing_dimension_reference"))
         .when(col_expr == "wrong_surrogate_key_mapping", F.lit("wrong_surrogate_key_mapping"))
         .when(col_expr == "missing_business_critical_attribute", F.lit("missing_business_attribute"))
         .when(col_expr == "business_rule_violation", F.lit("business_rule_violation"))
         .when(col_expr == "promotion_campaign_drift", F.lit("promotion_campaign_drift"))
         .when(col_expr == "campaign_attribute_inconsistency", F.lit("campaign_attribute_inconsistency"))
         .when(col_expr == "transaction_volume_anomaly", F.lit("transaction_volume_anomaly"))
         .when(col_expr == "revenue_anomaly", F.lit("revenue_anomaly"))
         .when(col_expr == "partial_batch_load", F.lit("partial_batch_load"))
         .when(col_expr == "timestamp_date_parsing_issue", F.lit("timestamp_date_issue"))
         .when(col_expr == "gradual_data_quality_degradation", F.lit("gradual_quality_degradation"))
         .when(col_expr == "one_to_many_join_explosion", F.lit("join_explosion"))
         .otherwise(F.lit("other"))
    )

def normalize_detected_issue_family(col_expr):
    return (
        F.when(col_expr == "duplicate_transaction_detected", F.lit("duplicate_transaction"))
         .when(col_expr == "missing_dimension_reference_detected", F.lit("missing_dimension_reference"))
         .when(col_expr == "missing_business_attribute_detected", F.lit("missing_business_attribute"))
         .when(col_expr == "business_rule_violation_detected", F.lit("business_rule_violation"))
         .when(col_expr == "transaction_volume_anomaly_detected", F.lit("transaction_volume_anomaly"))
         .when(col_expr == "revenue_anomaly_detected", F.lit("revenue_anomaly"))
         .when(col_expr == "timestamp_date_issue_detected", F.lit("timestamp_date_issue"))
         .when(col_expr == "gradual_quality_degradation_detected", F.lit("gradual_quality_degradation"))
         .when(col_expr == "join_explosion_indicator_detected", F.lit("join_explosion"))
         .otherwise(F.lit("other"))
    )

# COMMAND ----------

# MAGIC %md
# MAGIC **set MLflow experiment**

# COMMAND ----------

mlflow.set_experiment(MLFLOW_EXPERIMENT_PATH)
print("MLflow experiment set:", MLFLOW_EXPERIMENT_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **read workflow outputs**

# COMMAND ----------

df_baseline = spark.table(BASELINE_TBL)
df_multi_agent = spark.table(MULTI_AGENT_TBL)
df_multi_agent_rag = spark.table(MULTI_AGENT_RAG_TBL)

print("Baseline rows:", df_baseline.count())
print("Multi-agent rows:", df_multi_agent.count())
print("Multi-agent + RAG rows:", df_multi_agent_rag.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **compute workflow metrics**

# COMMAND ----------

baseline_total = df_baseline.count()
baseline_high = df_baseline.filter(F.col("severity") == "high").count()
baseline_medium = df_baseline.filter(F.col("severity") == "medium").count()
baseline_distinct_types = df_baseline.select("issue_type").distinct().count()

multi_total = df_multi_agent.count()
multi_success = df_multi_agent.filter(F.col("_generation_status") == "SUCCESS").count()
multi_high = df_multi_agent.filter(F.col("impact_label") == "high").count()
multi_low = df_multi_agent.filter(F.col("impact_label") == "low").count()
multi_distinct_types = df_multi_agent.select("issue_type").distinct().count()
multi_avg_report_len = df_multi_agent.select(F.avg(F.length("final_report")).alias("v")).first()["v"] or 0
multi_avg_sql_len = df_multi_agent.select(F.avg(F.length("validation_sql")).alias("v")).first()["v"] or 0

rag_total = df_multi_agent_rag.count()
rag_success = df_multi_agent_rag.filter(F.col("_generation_status") == "SUCCESS").count()
rag_high = df_multi_agent_rag.filter(F.col("impact_label") == "high").count()
rag_low = df_multi_agent_rag.filter(F.col("impact_label") == "low").count()
rag_distinct_types = df_multi_agent_rag.select("issue_type").distinct().count()
rag_avg_report_len = df_multi_agent_rag.select(F.avg(F.length("final_report")).alias("v")).first()["v"] or 0
rag_avg_sql_len = df_multi_agent_rag.select(F.avg(F.length("validation_sql")).alias("v")).first()["v"] or 0
rag_avg_context = df_multi_agent_rag.select(F.avg("retrieved_context_count").alias("v")).first()["v"] or 0

# COMMAND ----------

# MAGIC %md
# MAGIC **create comparison summary rows**

# COMMAND ----------

summary_rows = [
    {
        "workflow_name": "baseline",
        "total_issue_rows": baseline_total,
        "successful_generation_rows": 0,
        "high_priority_rows": baseline_high,
        "medium_or_low_priority_rows": baseline_medium,
        "distinct_issue_types": baseline_distinct_types,
        "avg_final_report_length": 0.0,
        "avg_validation_sql_length": 0.0,
        "avg_retrieved_context_count": 0.0,
        "generation_success_rate": 0.0
    },
    {
        "workflow_name": "multi_agent",
        "total_issue_rows": multi_total,
        "successful_generation_rows": multi_success,
        "high_priority_rows": multi_high,
        "medium_or_low_priority_rows": multi_low,
        "distinct_issue_types": multi_distinct_types,
        "avg_final_report_length": float(multi_avg_report_len),
        "avg_validation_sql_length": float(multi_avg_sql_len),
        "avg_retrieved_context_count": 0.0,
        "generation_success_rate": safe_avg(multi_success, multi_total)
    },
    {
        "workflow_name": "multi_agent_rag",
        "total_issue_rows": rag_total,
        "successful_generation_rows": rag_success,
        "high_priority_rows": rag_high,
        "medium_or_low_priority_rows": rag_low,
        "distinct_issue_types": rag_distinct_types,
        "avg_final_report_length": float(rag_avg_report_len),
        "avg_validation_sql_length": float(rag_avg_sql_len),
        "avg_retrieved_context_count": float(rag_avg_context),
        "generation_success_rate": safe_avg(rag_success, rag_total)
    }
]

# COMMAND ----------

# MAGIC %md
# MAGIC **create comparison summary DataFrame**

# COMMAND ----------

summary_schema = StructType([
    StructField("workflow_name", StringType(), True),
    StructField("total_issue_rows", LongType(), True),
    StructField("successful_generation_rows", LongType(), True),
    StructField("high_priority_rows", LongType(), True),
    StructField("medium_or_low_priority_rows", LongType(), True),
    StructField("distinct_issue_types", LongType(), True),
    StructField("avg_final_report_length", DoubleType(), True),
    StructField("avg_validation_sql_length", DoubleType(), True),
    StructField("avg_retrieved_context_count", DoubleType(), True),
    StructField("generation_success_rate", DoubleType(), True),
])

df_summary = (
    spark.createDataFrame(summary_rows, schema=summary_schema)
         .withColumn("_comparison_run_ts", F.lit(RUN_TS))
         .withColumn("_compared_at_utc", F.current_timestamp())
)

display(df_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC **build detailed comparison table**

# COMMAND ----------

df_baseline_detailed = (
    df_baseline
    .select(
        F.lit("baseline").alias("workflow_name"),
        "sales_sk",
        "sales_id",
        "issue_type",
        "table_name",
        "severity",
        "affected_records"
    )
    .withColumn("impact_label", F.lit(None).cast("string"))
    .withColumn("issue_summary", F.lit(None).cast("string"))
    .withColumn("likely_root_cause", F.lit(None).cast("string"))
    .withColumn("recommendation", F.lit(None).cast("string"))
    .withColumn("validation_sql", F.lit(None).cast("string"))
    .withColumn("final_report", F.lit(None).cast("string"))
    .withColumn("retrieved_context_count", F.lit(0).cast("long"))
)

df_multi_detailed = (
    df_multi_agent
    .select(
        F.lit("multi_agent").alias("workflow_name"),
        "sales_sk",
        "sales_id",
        "issue_type",
        "table_name",
        "severity",
        "affected_records",
        "impact_label",
        "issue_summary",
        "likely_root_cause",
        "recommendation",
        "validation_sql",
        "final_report",
        "retrieved_context_count"
    )
)

df_rag_detailed = (
    df_multi_agent_rag
    .select(
        F.lit("multi_agent_rag").alias("workflow_name"),
        "sales_sk",
        "sales_id",
        "issue_type",
        "table_name",
        "severity",
        "affected_records",
        "impact_label",
        "issue_summary",
        "likely_root_cause",
        "recommendation",
        "validation_sql",
        "final_report",
        "retrieved_context_count"
    )
)

df_detailed = (
    df_baseline_detailed
    .unionByName(df_multi_detailed, allowMissingColumns=True)
    .unionByName(df_rag_detailed, allowMissingColumns=True)
    .withColumn("_comparison_run_ts", F.lit(RUN_TS))
    .withColumn("_compared_at_utc", F.current_timestamp())
)

display(df_detailed.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC **Ground-truth inputs**

# COMMAND ----------

df_gt_record = spark.table(GT_RECORD_TBL)
df_gt_promo = spark.table(GT_PROMO_TBL)
df_gt_metric = spark.table(GT_METRIC_TBL)

df_gt_all = (
    df_gt_record.select("sales_id", "issue_type")
    .unionByName(
        df_gt_promo.select("sales_id", "issue_type"),
        allowMissingColumns=True
    )
    .unionByName(
        df_gt_metric.select("sales_id", "issue_type"),
        allowMissingColumns=True
    )
    .withColumn("issue_family", normalize_gt_issue_family(F.col("issue_type")))
    .filter(F.col("sales_id").isNotNull())
    .dropDuplicates(["sales_id", "issue_family"])
)

display(df_gt_all)
print("Ground-truth rows:", df_gt_all.count())

# COMMAND ----------

# MAGIC %md
# MAGIC **prepare workflow outputs for GT matching**

# COMMAND ----------

df_baseline_eval = (
    df_baseline
    .select(
        F.lit("baseline").alias("workflow_name"),
        "sales_id",
        "issue_type"
    )
    .withColumn("issue_family", normalize_detected_issue_family(F.col("issue_type")))
    .filter(F.col("sales_id").isNotNull())
    .dropDuplicates(["workflow_name", "sales_id", "issue_family"])
)

df_multi_eval = (
    df_multi_agent
    .select(
        F.lit("multi_agent").alias("workflow_name"),
        "sales_id",
        "issue_type",
        "rank_position"
    )
    .withColumn("issue_family", normalize_detected_issue_family(F.col("issue_type")))
    .filter(F.col("sales_id").isNotNull())
    .dropDuplicates(["workflow_name", "sales_id", "issue_family"])
)

df_rag_eval = (
    df_multi_agent_rag
    .select(
        F.lit("multi_agent_rag").alias("workflow_name"),
        "sales_id",
        "issue_type",
        "rank_position"
    )
    .withColumn("issue_family", normalize_detected_issue_family(F.col("issue_type")))
    .filter(F.col("sales_id").isNotNull())
    .dropDuplicates(["workflow_name", "sales_id", "issue_family"])
)

df_detected_eval = (
    df_baseline_eval
    .unionByName(df_multi_eval, allowMissingColumns=True)
    .unionByName(df_rag_eval, allowMissingColumns=True)
)

display(df_detected_eval)

# COMMAND ----------

# MAGIC %md
# MAGIC **ground-truth recall by workflow**

# COMMAND ----------

gt_total = df_gt_all.count()

df_gt_matches = (
    df_detected_eval.alias("d")
    .join(
        df_gt_all.alias("g"),
        on=[
            F.col("d.sales_id") == F.col("g.sales_id"),
            F.col("d.issue_family") == F.col("g.issue_family")
        ],
        how="inner"
    )
    .select(
        F.col("d.workflow_name").alias("workflow_name"),
        F.col("d.sales_id").alias("sales_id"),
        F.col("d.issue_family").alias("issue_family")
    )
    .dropDuplicates()
)

df_gt_recall = (
    df_gt_matches
    .groupBy("workflow_name")
    .agg(F.count("*").alias("matched_ground_truth_rows"))
    .withColumn("total_ground_truth_rows", F.lit(gt_total))
    .withColumn(
        "ground_truth_recall",
        F.round(F.col("matched_ground_truth_rows") / F.col("total_ground_truth_rows"), 4)
    )
)

display(df_gt_recall)

# COMMAND ----------

# MAGIC %md
# MAGIC **top-k hit rate for ranked workflows**

# COMMAND ----------

top_k_values = [10, 20, 50]

topk_rows = []

for workflow_name, df_workflow in [
    ("multi_agent", df_multi_eval),
    ("multi_agent_rag", df_rag_eval)
]:
    for k in top_k_values:
        df_topk = df_workflow.filter(F.col("rank_position") <= k)

        matched = (
            df_topk.alias("d")
            .join(
                df_gt_all.alias("g"),
                on=[
                    F.col("d.sales_id") == F.col("g.sales_id"),
                    F.col("d.issue_family") == F.col("g.issue_family")
                ],
                how="inner"
            )
            .select(
                F.col("d.sales_id").alias("sales_id"),
                F.col("d.issue_family").alias("issue_family")
            )
            .dropDuplicates()
            .count()
        )

        topk_rows.append({
            "workflow_name": workflow_name,
            "top_k": k,
            "matched_top_k_rows": matched,
            "top_k_hit_rate": round(float(matched) / float(k), 4) if k > 0 else 0.0
        })

topk_schema = StructType([
    StructField("workflow_name", StringType(), True),
    StructField("top_k", LongType(), True),
    StructField("matched_top_k_rows", LongType(), True),
    StructField("top_k_hit_rate", DoubleType(), True),
])

df_topk = spark.createDataFrame(topk_rows, schema=topk_schema)
display(df_topk)

# COMMAND ----------

# MAGIC %md
# MAGIC **data-driven + ground-truth-aware scoring**

# COMMAND ----------

max_distinct_issue_types = max(r["distinct_issue_types"] for r in summary_rows) or 1
max_high_priority_ratio = max(
    safe_avg(r["high_priority_rows"], r["total_issue_rows"]) for r in summary_rows
) or 1
max_avg_report_length = max(r["avg_final_report_length"] for r in summary_rows) or 1
max_avg_sql_length = max(r["avg_validation_sql_length"] for r in summary_rows) or 1
max_avg_retrieved_context = max(r["avg_retrieved_context_count"] for r in summary_rows) or 1

gt_recall_map = {
    r["workflow_name"]: r["ground_truth_recall"]
    for r in df_gt_recall.collect()
}

top10_map = {
    r["workflow_name"]: r["top_k_hit_rate"]
    for r in df_topk.filter(F.col("top_k") == 10).collect()
}

selection_rows = []

for row in summary_rows:
    workflow_name = row["workflow_name"]

    distinct_issue_ratio = safe_avg(row["distinct_issue_types"], max_distinct_issue_types)
    high_priority_ratio = safe_avg(row["high_priority_rows"], row["total_issue_rows"])
    normalized_high_priority_ratio = safe_avg(high_priority_ratio, max_high_priority_ratio)
    generation_success_rate = row["generation_success_rate"]
    normalized_report_length = safe_avg(row["avg_final_report_length"], max_avg_report_length)
    normalized_sql_length = safe_avg(row["avg_validation_sql_length"], max_avg_sql_length)
    normalized_context = safe_avg(row["avg_retrieved_context_count"], max_avg_retrieved_context)

    gt_recall_value = gt_recall_map.get(workflow_name, 0.0)
    top10_hit_rate = top10_map.get(workflow_name, 0.0)

    detection_score = 1.0 + 4.0 * (
        0.7 * gt_recall_value +
        0.3 * distinct_issue_ratio
    )

    prioritization_score = 1.0 + 4.0 * (
        0.6 * top10_hit_rate +
        0.4 * normalized_high_priority_ratio
    )

    explanation_score = 1.0 + 4.0 * (
        0.6 * generation_success_rate +
        0.4 * normalized_report_length
    )

    groundedness_score = 1.0 + 4.0 * normalized_context

    efficiency_component = (
        0.6 * (1.0 - normalized_context) +
        0.4 * (1.0 if workflow_name == "baseline" else generation_success_rate)
    )
    operational_efficiency_score = 1.0 + 4.0 * efficiency_component

    usability_score = 1.0 + 4.0 * (
        0.4 * generation_success_rate +
        0.3 * normalized_report_length +
        0.3 * normalized_sql_length
    )

    final_weighted_score = (
        detection_score * WEIGHT_DETECTION_COVERAGE +
        prioritization_score * WEIGHT_PRIORITIZATION +
        explanation_score * WEIGHT_EXPLANATION +
        groundedness_score * WEIGHT_GROUNDEDNESS +
        operational_efficiency_score * WEIGHT_EFFICIENCY +
        usability_score * WEIGHT_ENGINEER_USABILITY
    )

    selection_rows.append({
        "workflow_name": workflow_name,
        "ground_truth_recall": round(float(gt_recall_value), 4),
        "top10_hit_rate": round(float(top10_hit_rate), 4),
        "detection_coverage_score": round(clamp_score(detection_score), 3),
        "prioritization_score": round(clamp_score(prioritization_score), 3),
        "explanation_quality_score": round(clamp_score(explanation_score), 3),
        "groundedness_score": round(clamp_score(groundedness_score), 3),
        "operational_efficiency_score": round(clamp_score(operational_efficiency_score), 3),
        "engineer_usability_score": round(clamp_score(usability_score), 3),
        "final_weighted_score": round(float(final_weighted_score), 3),
    })

# COMMAND ----------

# MAGIC %md
# MAGIC **create workflow selection table**

# COMMAND ----------

selection_schema = StructType([
    StructField("workflow_name", StringType(), True),
    StructField("ground_truth_recall", DoubleType(), True),
    StructField("top10_hit_rate", DoubleType(), True),
    StructField("detection_coverage_score", DoubleType(), True),
    StructField("prioritization_score", DoubleType(), True),
    StructField("explanation_quality_score", DoubleType(), True),
    StructField("groundedness_score", DoubleType(), True),
    StructField("operational_efficiency_score", DoubleType(), True),
    StructField("engineer_usability_score", DoubleType(), True),
    StructField("final_weighted_score", DoubleType(), True),
])

df_selection = spark.createDataFrame(selection_rows, schema=selection_schema)

best_score = df_selection.agg(F.max("final_weighted_score").alias("m")).first()["m"]

df_selection = (
    df_selection
    .withColumn("is_selected_for_langgraph", F.col("final_weighted_score") == F.lit(best_score))
    .withColumn(
        "selection_reason",
        F.when(
            F.col("is_selected_for_langgraph") & (F.col("workflow_name") == "multi_agent_rag"),
            F.lit("Selected because it achieved the strongest overall score across ground-truth recall, prioritization, explanation quality, and groundedness.")
        ).when(
            F.col("is_selected_for_langgraph") & (F.col("workflow_name") == "multi_agent"),
            F.lit("Selected because it achieved the best overall balance of quality and efficiency without retrieval overhead.")
        ).when(
            F.col("is_selected_for_langgraph") & (F.col("workflow_name") == "baseline"),
            F.lit("Selected because it achieved the strongest overall balance under the current evaluation criteria.")
        ).otherwise(
            F.lit("Not selected as the final production orchestration workflow.")
        )
    )
    .withColumn("_selection_run_ts", F.lit(RUN_TS))
    .withColumn("_selected_at_utc", F.current_timestamp())
)

display(df_selection.orderBy(F.col("final_weighted_score").desc()))

# COMMAND ----------

# MAGIC %md
# MAGIC **log metrics to MLflow**

# COMMAND ----------

for row in summary_rows:
    workflow_name = row["workflow_name"]
    selection_row = [r for r in selection_rows if r["workflow_name"] == workflow_name][0]

    with mlflow.start_run(run_name=f"workflow_compare_{workflow_name}_{RUN_TS}", nested=True):
        mlflow.log_param("workflow_name", workflow_name)
        mlflow.log_param("comparison_run_ts", RUN_TS)

        mlflow.log_metric("total_issue_rows", row["total_issue_rows"])
        mlflow.log_metric("successful_generation_rows", row["successful_generation_rows"])
        mlflow.log_metric("high_priority_rows", row["high_priority_rows"])
        mlflow.log_metric("medium_or_low_priority_rows", row["medium_or_low_priority_rows"])
        mlflow.log_metric("distinct_issue_types", row["distinct_issue_types"])
        mlflow.log_metric("avg_final_report_length", row["avg_final_report_length"])
        mlflow.log_metric("avg_validation_sql_length", row["avg_validation_sql_length"])
        mlflow.log_metric("avg_retrieved_context_count", row["avg_retrieved_context_count"])
        mlflow.log_metric("generation_success_rate", row["generation_success_rate"])

        mlflow.log_metric("ground_truth_recall", selection_row["ground_truth_recall"])
        mlflow.log_metric("top10_hit_rate", selection_row["top10_hit_rate"])
        mlflow.log_metric("detection_coverage_score", selection_row["detection_coverage_score"])
        mlflow.log_metric("prioritization_score", selection_row["prioritization_score"])
        mlflow.log_metric("explanation_quality_score", selection_row["explanation_quality_score"])
        mlflow.log_metric("groundedness_score", selection_row["groundedness_score"])
        mlflow.log_metric("operational_efficiency_score", selection_row["operational_efficiency_score"])
        mlflow.log_metric("engineer_usability_score", selection_row["engineer_usability_score"])
        mlflow.log_metric("final_weighted_score", selection_row["final_weighted_score"])

print("MLflow logging completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC **write comparison summary**

# COMMAND ----------

(
    df_summary.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SUMMARY_PATH)
)

register_external_delta_table(SUMMARY_TBL, SUMMARY_PATH)

print("Workflow comparison summary written successfully:")
print(SUMMARY_TBL, "->", SUMMARY_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write detailed comparison**

# COMMAND ----------

(
    df_detailed.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(DETAILED_PATH)
)

register_external_delta_table(DETAILED_TBL, DETAILED_PATH)

print("Workflow comparison detailed table written successfully:")
print(DETAILED_TBL, "->", DETAILED_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write workflow selection summary**

# COMMAND ----------

(
    df_selection.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(SELECTION_PATH)
)

register_external_delta_table(SELECTION_TBL, SELECTION_PATH)

print("Workflow selection summary written successfully:")
print(SELECTION_TBL, "->", SELECTION_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **write ground-truth evaluation output**

# COMMAND ----------

df_gt_eval = (
    df_gt_recall
    .join(
        df_topk.groupBy("workflow_name").agg(F.max("top_k_hit_rate").alias("best_top_k_hit_rate")),
        on="workflow_name",
        how="left"
    )
    .withColumn("_evaluation_run_ts", F.lit(RUN_TS))
    .withColumn("_evaluated_at_utc", F.current_timestamp())
)

(
    df_gt_eval.write
        .format("delta")
        .mode(LOAD_MODE)
        .option("overwriteSchema", "true")
        .save(GT_EVAL_PATH)
)

register_external_delta_table(GT_EVAL_TBL, GT_EVAL_PATH)

print("Ground-truth evaluation table written successfully:")
print(GT_EVAL_TBL, "->", GT_EVAL_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC **validation summary**

# COMMAND ----------

validation_rows = [
    ("workflow_comparison_summary", spark.table(SUMMARY_TBL).count()),
    ("workflow_comparison_detailed", spark.table(DETAILED_TBL).count()),
    ("workflow_selection_summary", spark.table(SELECTION_TBL).count()),
    ("workflow_groundtruth_evaluation", spark.table(GT_EVAL_TBL).count()),
]

validation_schema = StructType([
    StructField("table_name", StringType(), True),
    StructField("row_count", LongType(), True),
])

df_validation = spark.createDataFrame(validation_rows, schema=validation_schema)
display(df_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC **workflow comparison view**

# COMMAND ----------

display(
    spark.table(SUMMARY_TBL)
         .orderBy("workflow_name")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **workflow selection view**

# COMMAND ----------

display(
    spark.table(SELECTION_TBL)
         .orderBy(F.col("final_weighted_score").desc())
)

# COMMAND ----------

# MAGIC %md
# MAGIC **ground-truth evaluation view**

# COMMAND ----------

display(
    spark.table(GT_EVAL_TBL)
         .orderBy("workflow_name")
)

# COMMAND ----------

# MAGIC %md
# MAGIC **final side-by-side sample**

# COMMAND ----------

display(
    spark.table(DETAILED_TBL)
         .select(
             "workflow_name",
             "sales_id",
             "issue_type",
             "severity",
             "impact_label",
             "issue_summary",
             "recommendation",
             "retrieved_context_count"
         )
         .orderBy("workflow_name", "issue_type")
         .limit(40)
)