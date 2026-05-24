# Pipeline Design

## Source
Kaggle Retail Store Star Schema Dataset

## Destination
Azure Data Lake Storage Gen2

## Planned Steps
1. Retrieve dataset from source location
2. Copy raw files into Bronze storage area
3. Trigger downstream Databricks processing
4. Log pipeline execution status
