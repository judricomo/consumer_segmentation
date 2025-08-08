"""
Cloud Composer DAG for beer customer segmentation ETL pipeline.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.google.cloud.operators.bigquery import BigQueryCreateEmptyDatasetOperator
from airflow.providers.google.cloud.operators.bigquery import BigQueryInsertJobOperator
from airflow.providers.google.cloud.operators.gcs import GCSCreateBucketOperator
from airflow.providers.google.cloud.transfers.gcs_to_bigquery import GCSToBigQueryOperator
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

# Configuration
PROJECT_ID = "your-gcp-project-id"
DATASET_ID = "beer_segmentation"
BUCKET_NAME = "your-beer-segmentation-bucket"
LOCATION = "us-central1"

# Default arguments
default_args = {
    'owner': 'data-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    'beer_segmentation_etl',
    default_args=default_args,
    description='ETL pipeline for beer customer segmentation data',
    schedule_interval='@daily',
    catchup=False,
    tags=['beer', 'segmentation', 'etl'],
)

# Task 1: Create BigQuery dataset if not exists
create_dataset = BigQueryCreateEmptyDatasetOperator(
    task_id='create_dataset',
    dataset_id=DATASET_ID,
    project_id=PROJECT_ID,
    location=LOCATION,
    exists_ok=True,
    dag=dag,
)

# Task 2: Create GCS bucket if not exists
create_bucket = GCSCreateBucketOperator(
    task_id='create_bucket',
    bucket_name=BUCKET_NAME,
    project_id=PROJECT_ID,
    location=LOCATION,
    dag=dag,
)

# Task 3: Extract event registration data
extract_events_sql = f"""
CREATE OR REPLACE TABLE `{PROJECT_ID}.{DATASET_ID}.event_registrations_staging` AS
SELECT 
    user_id,
    registration_date,
    age,
    location,
    music_preferences,
    food_preferences,
    sports_interests,
    event_type,
    campaign_source,
    CASE 
        WHEN event_type IN ('concert', 'music_festival') THEN 0.8
        WHEN event_type IN ('food_event', 'brewery_tour') THEN 0.7
        WHEN event_type IN ('sports_game', 'outdoor_event') THEN 0.6
        ELSE 0.5
    END as engagement_score,
    CURRENT_TIMESTAMP() as processed_at
FROM `{PROJECT_ID}.raw_data.event_registrations`
WHERE registration_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)
    AND user_id IS NOT NULL
    AND age BETWEEN 18 AND 100
"""

extract_events = BigQueryInsertJobOperator(
    task_id='extract_events',
    configuration={
        "query": {
            "query": extract_events_sql,
            "useLegacySql": False,
        }
    },
    dag=dag,
)

# Task 4: Extract bottle-cap redemption data
extract_redemptions_sql = f"""
CREATE OR REPLACE TABLE `{PROJECT_ID}.{DATASET_ID}.bottle_cap_redemptions_staging` AS
SELECT 
    user_id,
    redemption_date,
    age,
    location,
    music_preferences,
    food_preferences,
    sports_interests,
    bottle_brand,
    prize_category,
    CASE 
        WHEN prize_category IN ('premium', 'exclusive') THEN 0.9
        WHEN prize_category IN ('standard', 'merchandise') THEN 0.7
        WHEN prize_category IN ('discount', 'coupon') THEN 0.5
        ELSE 0.4
    END as engagement_score,
    CURRENT_TIMESTAMP() as processed_at
FROM `{PROJECT_ID}.raw_data.bottle_cap_redemptions`
WHERE redemption_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)
    AND user_id IS NOT NULL
    AND age BETWEEN 18 AND 100
"""

extract_redemptions = BigQueryInsertJobOperator(
    task_id='extract_redemptions',
    configuration={
        "query": {
            "query": extract_redemptions_sql,
            "useLegacySql": False,
        }
    },
    dag=dag,
)

# Task 5: Data quality checks
def check_data_quality(**context):
    """Perform data quality checks on extracted data."""
    from google.cloud import bigquery
    
    client = bigquery.Client(project=PROJECT_ID)
    
    # Check event registrations
    events_query = f"""
    SELECT 
        COUNT(*) as total_records,
        COUNT(DISTINCT user_id) as unique_users,
        COUNT(*) - COUNT(age) as missing_age,
        COUNT(*) - COUNT(location) as missing_location
    FROM `{PROJECT_ID}.{DATASET_ID}.event_registrations_staging`
    """
    
    events_result = client.query(events_query).to_dataframe()
    print("Event registrations quality check:")
    print(events_result)
    
    # Check redemptions
    redemptions_query = f"""
    SELECT 
        COUNT(*) as total_records,
        COUNT(DISTINCT user_id) as unique_users,
        COUNT(*) - COUNT(age) as missing_age,
        COUNT(*) - COUNT(location) as missing_location
    FROM `{PROJECT_ID}.{DATASET_ID}.bottle_cap_redemptions_staging`
    """
    
    redemptions_result = client.query(redemptions_query).to_dataframe()
    print("Bottle-cap redemptions quality check:")
    print(redemptions_result)
    
    # Quality thresholds
    min_records = 1000
    max_missing_pct = 0.1
    
    for result, name in [(events_result, 'events'), (redemptions_result, 'redemptions')]:
        total = result['total_records'].iloc[0]
        missing_age_pct = result['missing_age'].iloc[0] / total
        missing_location_pct = result['missing_location'].iloc[0] / total
        
        if total < min_records:
            raise ValueError(f"{name}: Insufficient records ({total} < {min_records})")
        
        if missing_age_pct > max_missing_pct:
            raise ValueError(f"{name}: Too many missing ages ({missing_age_pct:.2%} > {max_missing_pct:.2%})")
        
        if missing_location_pct > max_missing_pct:
            raise ValueError(f"{name}: Too many missing locations ({missing_location_pct:.2%} > {max_missing_pct:.2%})")
    
    print("All data quality checks passed!")

data_quality_check = PythonOperator(
    task_id='data_quality_check',
    python_callable=check_data_quality,
    dag=dag,
)

# Task 6: Create final production tables
create_final_tables_sql = f"""
-- Create final event registrations table
CREATE OR REPLACE TABLE `{PROJECT_ID}.{DATASET_ID}.event_registrations` AS
SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.event_registrations_staging`;

-- Create final bottle-cap redemptions table  
CREATE OR REPLACE TABLE `{PROJECT_ID}.{DATASET_ID}.bottle_cap_redemptions` AS
SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.bottle_cap_redemptions_staging`;

-- Create combined user interactions view
CREATE OR REPLACE VIEW `{PROJECT_ID}.{DATASET_ID}.user_interactions` AS
SELECT 
    user_id,
    registration_date as interaction_date,
    'event_registration' as interaction_type,
    age,
    location,
    music_preferences,
    food_preferences, 
    sports_interests,
    engagement_score,
    processed_at
FROM `{PROJECT_ID}.{DATASET_ID}.event_registrations`

UNION ALL

SELECT 
    user_id,
    redemption_date as interaction_date,
    'bottle_cap_redemption' as interaction_type,
    age,
    location,
    music_preferences,
    food_preferences,
    sports_interests, 
    engagement_score,
    processed_at
FROM `{PROJECT_ID}.{DATASET_ID}.bottle_cap_redemptions`;
"""

create_final_tables = BigQueryInsertJobOperator(
    task_id='create_final_tables',
    configuration={
        "query": {
            "query": create_final_tables_sql,
            "useLegacySql": False,
        }
    },
    dag=dag,
)

# Task 7: Export data to GCS for ML pipeline
export_to_gcs_sql = f"""
EXPORT DATA OPTIONS(
    uri='gs://{BUCKET_NAME}/processed/user_interactions_*.parquet',
    format='PARQUET', 
    overwrite=true
) AS
SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.user_interactions`
WHERE interaction_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)
"""

export_to_gcs = BigQueryInsertJobOperator(
    task_id='export_to_gcs',
    configuration={
        "query": {
            "query": export_to_gcs_sql,
            "useLegacySql": False,
        }
    },
    dag=dag,
)

# Task 8: Trigger ML pipeline
trigger_ml_pipeline = BashOperator(
    task_id='trigger_ml_pipeline',
    bash_command=f"""
    gcloud dataflow jobs run beer-segmentation-ml-$(date +%Y%m%d-%H%M%S) \
        --gcs-location gs://{BUCKET_NAME}/templates/ml_pipeline_template \
        --region {LOCATION} \
        --parameters input_path=gs://{BUCKET_NAME}/processed/user_interactions_*.parquet
    """,
    dag=dag,
)

# Task dependencies
create_dataset >> extract_events
create_bucket >> export_to_gcs

extract_events >> data_quality_check
extract_redemptions >> data_quality_check

data_quality_check >> create_final_tables
create_final_tables >> export_to_gcs
export_to_gcs >> trigger_ml_pipeline 