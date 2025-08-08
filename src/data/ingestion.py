"""
Data ingestion module for beer customer segmentation project.
"""

import pandas as pd
from google.cloud import bigquery
from google.cloud import storage
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DataIngester:
    """Handles data ingestion from BigQuery and Cloud Storage."""
    
    def __init__(self, project_id: str, dataset_id: str = "beer_segmentation"):
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.bq_client = bigquery.Client(project=project_id)
        self.storage_client = storage.Client(project=project_id)
    
    def load_event_registrations(self, days_back: int = 365) -> pd.DataFrame:
        """Load event registration data from BigQuery."""
        query = f"""
        SELECT 
            user_id, registration_date, age, location,
            music_preferences, food_preferences, sports_interests,
            event_type, campaign_source
        FROM `{self.project_id}.{self.dataset_id}.event_registrations`
        WHERE registration_date >= DATE_SUB(CURRENT_DATE(), INTERVAL {days_back} DAY)
        """
        
        logger.info(f"Loading event registration data from last {days_back} days")
        df = self.bq_client.query(query).to_dataframe()
        logger.info(f"Loaded {len(df):,} event registration records")
        return df
    
    def load_bottle_cap_redemptions(self, days_back: int = 365) -> pd.DataFrame:
        """Load bottle-cap redemption data from BigQuery."""
        query = f"""
        SELECT 
            user_id, redemption_date, age, location,
            music_preferences, food_preferences, sports_interests,
            bottle_brand, prize_category
        FROM `{self.project_id}.{self.dataset_id}.bottle_cap_redemptions`
        WHERE redemption_date >= DATE_SUB(CURRENT_DATE(), INTERVAL {days_back} DAY)
        """
        
        logger.info(f"Loading bottle-cap redemption data from last {days_back} days")
        df = self.bq_client.query(query).to_dataframe()
        logger.info(f"Loaded {len(df):,} bottle-cap redemption records")
        return df
    
    def combine_user_data(self, events_df: pd.DataFrame, redemptions_df: pd.DataFrame) -> pd.DataFrame:
        """Combine event and redemption data into unified user profiles."""
        # Add source identifiers
        events_df['data_source'] = 'event_registration'
        redemptions_df['data_source'] = 'bottle_cap_redemption'
        
        # Standardize date columns
        events_df['interaction_date'] = events_df['registration_date']
        redemptions_df['interaction_date'] = redemptions_df['redemption_date']
        
        # Select common columns
        common_cols = ['user_id', 'interaction_date', 'age', 'location',
                      'music_preferences', 'food_preferences', 'sports_interests', 'data_source']
        
        # Combine datasets
        combined_df = pd.concat([
            events_df[common_cols],
            redemptions_df[common_cols]
        ], ignore_index=True)
        
        logger.info(f"Combined dataset: {len(combined_df):,} records")
        return combined_df 