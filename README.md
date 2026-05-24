# Agentic Data Quality Triage

A multi-agent system for detecting, explaining, ranking, and recommending fixes for data quality issues in retail analytics pipelines. Built as part of the UTS iLab Capstone Project (Group iLab 07-1).

---

## What This Project Does

Traditional data quality monitoring tools detect problems but stop there. An engineer still has to manually figure out what caused an issue, which reports are affected, how serious it is, and what to do next. When dozens of alerts come in at once, the most critical ones get buried.

This system goes beyond detection. It uses a pipeline of specialised agents to turn raw validation failures into ranked, explained, and actionable triage outputs that analytics engineers can act on directly.

---

## Architecture Overview

```
Kaggle Dataset
     |
Azure Data Factory
     |
ADLS Gen2 (Bronze / Silver / Gold)
     |
Azure Databricks
     |-- SQL Validation Checks
     |-- Anomaly Detection
     |-- Drift Detection
     |-- Issue Injection (controlled testing)
     |
LangGraph Multi-Agent Workflow
     |-- Route Issue Agent
     |-- Summary and Root Cause Agent
     |-- Impact Ranking Agent
     |-- RAG Retrieval Agent
     |-- Recommendation and Report Agent
     |
Outputs
     |-- Power BI Dashboard
     |-- Streamlit Chatbot
     |-- Logic Apps Alerts (Teams + Email)
     |
MLflow (workflow evaluation and comparison)
```

---

## Three Workflow Variants

| Workflow | Approach | What It Adds |
|---|---|---|
| Baseline Detection | SQL checks, anomaly, drift detection | Issue list with evidence |
| Multi-Agent Triage | Specialised agents on top of baseline | Summaries, root causes, impact ranking, recommendations |
| Multi-Agent + RAG | Above plus knowledge base retrieval | Grounded explanations tied to schema docs, KPI definitions, runbooks |

---

## Repo Structure

```
agentic-data-quality-triage/
|
|-- agents/                          # LangGraph agent implementations
|   |-- routing_agent.py             # Routes each issue to the right detection agent
|   |-- summary_rootcause_agent.py   # Generates issue summaries and root cause explanations
|   |-- impact_ranking_agent.py      # Scores and ranks issues by business impact
|   |-- retrieval_agent.py           # RAG retrieval from the knowledge base
|   |-- recommendation_report_agent.py  # Generates recommendations, validation SQL, final report
|
|-- graphs/
|   |-- multi_agent_rag_graph.py     # Full LangGraph workflow definition
|
|-- utils/
|   |-- state_models.py              # WorkflowState TypedDict shared across all agents
|   |-- prompts.py                   # System prompts for LLM agents
|   |-- aoai_client.py               # Azure OpenAI client setup
|   |-- retrieval_utils.py           # Helpers for RAG chunking and similarity search
|
|-- DB-notebooks/                    # Databricks notebooks (run in order)
|   |-- ingestion/                   # 01 - Ingest CSV files into Bronze Delta tables
|   |-- preprocessing/               # 02 - Clean Bronze to Silver star schema
|   |-- issue_injection/             # 03a/b/c - Inject controlled data quality issues
|   |-- baseline/                    # 04 - Run baseline SQL detection workflow
|   |-- agents/                      # 05-06, 11 - Run individual agent notebooks
|   |-- rag/                         # 07-10 - Build RAG knowledge base and run retrieval
|   |-- langgraph_orchestration/     # 13 - Run full LangGraph end-to-end workflow
|   |-- evaluation/                  # 12 - Compare workflows with MLflow
|   |-- Chat_bot_&_Logic_Apps_Support_Tables/  # 15-17 - Chatbot support tables and alerts
|
|-- BI-Outputs/
|   |-- 14_prepare_powerbi_outputs.py  # Prepare Gold tables for Power BI
|   |-- powerbi_notes.md               # Dashboard notes and field descriptions
|
|-- chatbot/
|   |-- app.py                       # Streamlit issue resolution chatbot
|   |-- requirements.txt             # Chatbot-specific dependencies
|   |-- app.yaml                     # Deployment config
|
|-- adf/
|   |-- ingestion/                   # Azure Data Factory pipeline and dataset JSON configs
|
|-- docs/                            # Architecture diagrams and proposal docs
|-- requirements.txt                 # Python dependencies for agents and utils
|-- .gitignore
```

---

## Injected Issue Types

The system was evaluated against 13 controlled issue scenarios:

1. Duplicate transactions
2. Missing dimension references
3. Wrong surrogate key mappings
4. Missing business-critical attributes
5. Business-rule violations
6. Promotion and campaign drift
7. Campaign attribute inconsistency
8. Transaction volume anomaly
9. Revenue anomaly
10. Partial batch load
11. Timestamp and date parsing issues
12. Gradual quality degradation
13. One-to-many join explosion

---

## Impact Scoring

Each issue is scored using a weighted formula across four dimensions:

| Dimension | Weight |
|---|---|
| Severity (high / medium / low) | 35% |
| Issue type sensitivity | 30% |
| Affected record volume | 20% |
| Table criticality | 15% |

The final score maps to a label: **critical**, **high**, **medium**, or **low**.

---

## RAG Knowledge Base

The RAG retrieval step pulls relevant context from six document types before any explanation or recommendation is generated:

- Data dictionary (table and column meanings)
- Data quality rules (thresholds and severity guidance)
- KPI definitions (revenue, volume, campaign metrics)
- Troubleshooting notes (known issue patterns)
- Resolution guidance (recommended fix steps)
- Pipeline documentation (ingestion and transformation context)

Documents are chunked, embedded with Azure OpenAI, and indexed in Databricks Vector Search.

---

## Evaluation Results (MLflow)

| Workflow | Detection Coverage | Engineer Usability | Groundedness | Final Weighted Score |
|---|---|---|---|---|
| Baseline | 3.21 | 1.00 | 1.00 | - |
| Multi-Agent | 3.21 | 4.55 | 1.00 | - |
| Multi-Agent + RAG | 3.21 | 5.00 | 5.00 | 3.98 |

Multi-Agent + RAG was selected as the best workflow based on usability and grounding scores.

---

## Setup and Requirements

### Python Dependencies

```
langgraph
langchain
openai
databricks-sdk
databricks-sql-connector
mlflow
pyspark
streamlit
pandas
pyarrow
```

Install with:

```bash
pip install -r requirements.txt
```

### Environment Variables

The following environment variables are required. Store them in Azure Key Vault and reference them via Databricks secrets.

```
AOAI_ENDPOINT         Azure OpenAI endpoint URL
AOAI_API_KEY          Azure OpenAI API key
AOAI_DEPLOYMENT       Chat model deployment name (e.g. gpt-4o-mini)
AOAI_EMBEDDING_MODEL  Embedding model deployment name
AOAI_API_VERSION      API version (e.g. 2024-10-21)

DATABRICKS_HOST       Databricks workspace hostname
DATABRICKS_HTTP_PATH  SQL warehouse HTTP path
DATABRICKS_TOKEN      Databricks personal access token
```

### Running the Notebooks

Run Databricks notebooks in this order:

```
01_ingest_raw_to_bronze.py
02_clean_bronze_to_silver.py
03a_inject_record_level_issues.py
03b_inject_promotion_drift.py
03c_inject_metric_anomalies.py
04_run_baseline_detection.py
05a_run_detection_agents.py
05b_run_summary_rootcause_agents.py
06_run_impact_ranking_agent.py
07_prepare_rag_document_source.py
08_chunk_rag_documents.py
09_create_embeddings_and_retrieval_index.py
10_run_rag_retrieval_agent.py
11a_run_recommendation_report_agent.py
11b_run_recommendation_report_agent_rag.py
12_compare_workflows_mlflow.py
13_run_langgraph_orchestration.py
14_prepare_powerbi_outputs.py
15_streamlit_chatbot_support.py
16_logicapps_alert_support.py
17_send_logicapps_alerts.py
```

### Running the Chatbot

```bash
cd chatbot
pip install -r requirements.txt
streamlit run app.py
```

Set the required environment variables before running. The chatbot connects to Databricks SQL and Azure OpenAI at runtime.

---

## Team

| Name | Student ID | Main Contribution |
|---|---|---|
| Reddy Motuku | 25102841 | Data foundation, Bronze/Silver pipeline, SQL validation checks, Gold reporting tables |
| Vastav Pradeep Bhagat | 25001520 | Issue injection, anomaly detection, Streamlit chatbot |
| Brendan Mendes | 25682283 | Drift detection, root cause analysis, alert preparation |
| Sai Prasad Kammari | 25693969 | RAG knowledge base, embeddings, action recommendation agent, Logic Apps alerts |
| Sai Lokesh Arvapalli | 25598311 | DQ validation, ground truth labels, MLflow evaluation, impact ranking, LangGraph orchestration |

University of Technology Sydney
36127 Innovation Lab: Capstone Project
Group iLab 07-1
