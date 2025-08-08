"""
Unit tests for data ingestion module.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from src.data.ingestion import DataIngester


@pytest.fixture
def mock_bq_client():
    """Mock BigQuery client."""
    client = Mock()
    return client


@pytest.fixture
def mock_storage_client():
    """Mock Cloud Storage client."""
    client = Mock()
    return client


@pytest.fixture
def sample_events_data():
    """Sample event registration data."""
    return pd.DataFrame({
        'user_id': ['user_1', 'user_2', 'user_3'],
        'registration_date': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03']),
        'age': [25, 35, 45],
        'location': ['SF, CA', 'NYC, NY', 'LA, CA'],
        'music_preferences': ['rock,jazz', 'pop,classical', 'country,blues'],
        'food_preferences': ['pizza,beer', 'sushi,wine', 'bbq,whiskey'],
        'sports_interests': ['football', 'basketball', 'baseball'],
        'event_type': ['concert', 'festival', 'tour'],
        'campaign_source': ['facebook', 'google', 'instagram']
    })


@pytest.fixture
def sample_redemptions_data():
    """Sample bottle-cap redemption data."""
    return pd.DataFrame({
        'user_id': ['user_4', 'user_5', 'user_6'],
        'redemption_date': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03']),
        'age': [28, 38, 48],
        'location': ['Austin, TX', 'Denver, CO', 'Seattle, WA'],
        'music_preferences': ['electronic,house', 'indie,alternative', 'folk,acoustic'],
        'food_preferences': ['tacos,beer', 'burgers,craft_beer', 'seafood,wine'],
        'sports_interests': ['soccer', 'hockey', 'tennis'],
        'bottle_brand': ['Brand A', 'Brand B', 'Brand C'],
        'prize_category': ['premium', 'standard', 'discount']
    })


class TestDataIngester:
    """Test cases for DataIngester class."""
    
    def test_init(self):
        """Test DataIngester initialization."""
        project_id = "test-project"
        dataset_id = "test-dataset"
        
        with patch('src.data.ingestion.bigquery.Client') as mock_bq, \
             patch('src.data.ingestion.storage.Client') as mock_storage:
            
            ingester = DataIngester(project_id, dataset_id)
            
            assert ingester.project_id == project_id
            assert ingester.dataset_id == dataset_id
            mock_bq.assert_called_once_with(project=project_id)
            mock_storage.assert_called_once_with(project=project_id)
    
    @patch('src.data.ingestion.bigquery.Client')
    def test_load_event_registrations(self, mock_bq_client, sample_events_data):
        """Test loading event registration data."""
        # Setup mock
        mock_query_job = Mock()
        mock_query_job.to_dataframe.return_value = sample_events_data
        mock_bq_client.return_value.query.return_value = mock_query_job
        
        ingester = DataIngester("test-project")
        result = ingester.load_event_registrations(days_back=30)
        
        # Assertions
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert list(result.columns) == list(sample_events_data.columns)
        mock_bq_client.return_value.query.assert_called_once()
    
    @patch('src.data.ingestion.bigquery.Client')
    def test_load_bottle_cap_redemptions(self, mock_bq_client, sample_redemptions_data):
        """Test loading bottle-cap redemption data."""
        # Setup mock
        mock_query_job = Mock()
        mock_query_job.to_dataframe.return_value = sample_redemptions_data
        mock_bq_client.return_value.query.return_value = mock_query_job
        
        ingester = DataIngester("test-project")
        result = ingester.load_bottle_cap_redemptions(days_back=30)
        
        # Assertions
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert list(result.columns) == list(sample_redemptions_data.columns)
    
    def test_combine_user_data(self, sample_events_data, sample_redemptions_data):
        """Test combining event and redemption data."""
        with patch('src.data.ingestion.bigquery.Client'), \
             patch('src.data.ingestion.storage.Client'):
            
            ingester = DataIngester("test-project")
            result = ingester.combine_user_data(sample_events_data, sample_redemptions_data)
            
            # Assertions
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 6  # 3 events + 3 redemptions
            assert 'data_source' in result.columns
            assert 'interaction_date' in result.columns
            assert result['data_source'].nunique() == 2
    
    def test_validate_data_quality(self, sample_events_data):
        """Test data quality validation."""
        with patch('src.data.ingestion.bigquery.Client'), \
             patch('src.data.ingestion.storage.Client'):
            
            ingester = DataIngester("test-project")
            metrics = ingester.validate_data_quality(sample_events_data, "test_data")
            
            # Assertions
            assert isinstance(metrics, dict)
            assert metrics['data_source'] == "test_data"
            assert metrics['total_records'] == 3
            assert metrics['unique_users'] == 3
            assert metrics['duplicate_records'] == 0
    
    def test_validate_data_quality_with_missing_values(self):
        """Test data quality validation with missing values."""
        # Create data with missing values
        data_with_missing = pd.DataFrame({
            'user_id': ['user_1', 'user_2', None],
            'age': [25, None, 45],
            'location': ['SF, CA', 'NYC, NY', 'LA, CA']
        })
        
        with patch('src.data.ingestion.bigquery.Client'), \
             patch('src.data.ingestion.storage.Client'):
            
            ingester = DataIngester("test-project")
            metrics = ingester.validate_data_quality(data_with_missing, "test_data")
            
            # Assertions
            assert metrics['missing_values']['user_id'] == 1
            assert metrics['missing_values']['age'] == 1
            assert metrics['missing_values']['location'] == 0


class TestDataIngesterIntegration:
    """Integration tests for DataIngester."""
    
    @patch('src.data.ingestion.bigquery.Client')
    @patch('src.data.ingestion.storage.Client')
    def test_full_pipeline_mock(self, mock_storage, mock_bq, 
                              sample_events_data, sample_redemptions_data):
        """Test full data ingestion pipeline with mocks."""
        # Setup mocks
        mock_query_job = Mock()
        mock_query_job.to_dataframe.side_effect = [sample_events_data, sample_redemptions_data]
        mock_bq.return_value.query.return_value = mock_query_job
        
        # Create ingester and run pipeline
        ingester = DataIngester("test-project")
        
        # Load data
        events_df = ingester.load_event_registrations(days_back=30)
        redemptions_df = ingester.load_bottle_cap_redemptions(days_back=30)
        
        # Validate data
        events_metrics = ingester.validate_data_quality(events_df, "events")
        redemptions_metrics = ingester.validate_data_quality(redemptions_df, "redemptions")
        
        # Combine data
        combined_df = ingester.combine_user_data(events_df, redemptions_df)
        
        # Assertions
        assert len(events_df) == 3
        assert len(redemptions_df) == 3
        assert len(combined_df) == 6
        assert events_metrics['total_records'] == 3
        assert redemptions_metrics['total_records'] == 3
        assert 'data_source' in combined_df.columns


@pytest.mark.parametrize("days_back,expected_calls", [
    (30, 1),
    (60, 1),
    (90, 1)
])
@patch('src.data.ingestion.bigquery.Client')
def test_load_events_with_different_date_ranges(mock_bq_client, days_back, expected_calls):
    """Test loading events with different date ranges."""
    mock_query_job = Mock()
    mock_query_job.to_dataframe.return_value = pd.DataFrame()
    mock_bq_client.return_value.query.return_value = mock_query_job
    
    ingester = DataIngester("test-project")
    ingester.load_event_registrations(days_back=days_back)
    
    assert mock_bq_client.return_value.query.call_count == expected_calls


def test_data_ingester_error_handling():
    """Test error handling in DataIngester."""
    with patch('src.data.ingestion.bigquery.Client') as mock_bq:
        mock_bq.side_effect = Exception("Connection failed")
        
        with pytest.raises(Exception):
            DataIngester("test-project") 