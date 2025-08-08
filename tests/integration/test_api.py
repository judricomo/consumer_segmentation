"""
Integration tests for FastAPI application.
"""

import pytest
import requests
from fastapi.testclient import TestClient
from unittest.mock import patch, Mock
import pandas as pd

# Import the FastAPI app
import sys
sys.path.append('../../deployments/fastapi')
from main import app


@pytest.fixture
def client():
    """Test client for FastAPI app."""
    return TestClient(app)


@pytest.fixture
def sample_customer_data():
    """Sample customer data for testing."""
    return {
        "user_id": "test_user_123",
        "age": 25,
        "location": "San Francisco, CA",
        "music_preferences": "rock,jazz",
        "food_preferences": "craft beer,pizza",
        "sports_interests": "football,basketball",
        "data_source": "api"
    }


@pytest.fixture
def sample_batch_data(sample_customer_data):
    """Sample batch data for testing."""
    return {
        "customers": [
            sample_customer_data,
            {
                "user_id": "test_user_456",
                "age": 35,
                "location": "New York, NY",
                "music_preferences": "pop,electronic",
                "food_preferences": "wine,sushi",
                "sports_interests": "basketball,tennis",
                "data_source": "api"
            }
        ]
    }


class TestHealthEndpoints:
    """Test health check endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns health status."""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "timestamp" in data
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "feature_engineer_loaded" in data
        assert "timestamp" in data


class TestPredictionEndpoints:
    """Test prediction endpoints."""
    
    @patch('main.predictor')
    @patch('main.feature_engineer')
    def test_single_prediction_success(self, mock_fe, mock_predictor, client, sample_customer_data):
        """Test successful single customer prediction."""
        # Mock predictor
        mock_predictor.loaded = True
        mock_result = pd.DataFrame({
            'user_id': ['test_user_123'],
            'segment': [1],
            'segment_label': ['Young Music Lovers'],
            'engagement_probability': [0.75],
            'engagement_tier': ['High']
        })
        mock_predictor.predict_full_customer_profile.return_value = mock_result
        
        # Mock feature engineer
        mock_fe.transform.return_value = pd.DataFrame([sample_customer_data])
        
        response = client.post("/predict", json=sample_customer_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["user_id"] == "test_user_123"
        assert data["segment"] == 1
        assert data["segment_label"] == "Young Music Lovers"
        assert data["engagement_probability"] == 0.75
        assert data["engagement_tier"] == "High"
    
    def test_single_prediction_model_not_loaded(self, client, sample_customer_data):
        """Test prediction when model is not loaded."""
        response = client.post("/predict", json=sample_customer_data)
        assert response.status_code == 503
        assert "Models not loaded" in response.json()["detail"]
    
    def test_single_prediction_invalid_data(self, client):
        """Test prediction with invalid data."""
        invalid_data = {
            "user_id": "test_user",
            "age": 150,  # Invalid age
            "location": "Test City"
        }
        
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    @patch('main.predictor')
    @patch('main.feature_engineer')
    def test_batch_prediction_success(self, mock_fe, mock_predictor, client, sample_batch_data):
        """Test successful batch prediction."""
        # Mock predictor
        mock_predictor.loaded = True
        mock_result = pd.DataFrame({
            'user_id': ['test_user_123', 'test_user_456'],
            'segment': [1, 2],
            'segment_label': ['Young Music Lovers', 'Food Enthusiasts'],
            'engagement_probability': [0.75, 0.65],
            'engagement_tier': ['High', 'Medium']
        })
        mock_predictor.predict_full_customer_profile.return_value = mock_result
        
        # Mock feature engineer
        mock_fe.transform.return_value = pd.DataFrame(sample_batch_data["customers"])
        
        response = client.post("/predict/batch", json=sample_batch_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["total_customers"] == 2
        assert len(data["predictions"]) == 2
        assert "processing_time_ms" in data
    
    @patch('main.predictor')
    @patch('main.feature_engineer')
    def test_segment_analysis(self, mock_fe, mock_predictor, client, sample_batch_data):
        """Test segment analysis endpoint."""
        # Mock predictor
        mock_predictor.loaded = True
        mock_analysis = {
            'segment_distribution': {'Young Music Lovers': 1, 'Food Enthusiasts': 1},
            'engagement_by_segment': {'Young Music Lovers': 0.75, 'Food Enthusiasts': 0.65},
            'total_customers': 2,
            'high_engagement_count': 1
        }
        mock_predictor.segment_analysis.return_value = mock_analysis
        
        # Mock feature engineer
        mock_fe.transform.return_value = pd.DataFrame(sample_batch_data["customers"])
        
        response = client.post("/analyze/segments", json=sample_batch_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["total_customers"] == 2
        assert data["high_engagement_count"] == 1
        assert "segment_distribution" in data
        assert "engagement_by_segment" in data


class TestUtilityEndpoints:
    """Test utility endpoints."""
    
    def test_top_engagement_candidates(self, client):
        """Test top engagement candidates endpoint."""
        response = client.get("/segments/top-engagement/50")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert "50" in data["message"]
    
    def test_trigger_retrain(self, client):
        """Test model retraining trigger."""
        response = client.post("/retrain")
        assert response.status_code == 200
        
        data = response.json()
        assert data["message"] == "Model retraining triggered"
        assert data["status"] == "processing"
    
    def test_get_metrics(self, client):
        """Test model metrics endpoint."""
        response = client.get("/metrics")
        assert response.status_code == 200
        
        data = response.json()
        assert "clustering_silhouette_score" in data
        assert "classification_accuracy" in data
        assert "classification_roc_auc" in data
        assert "last_updated" in data
        assert "data_drift_detected" in data


class TestAPIValidation:
    """Test API input validation."""
    
    def test_customer_data_validation(self, client):
        """Test customer data validation."""
        # Test missing required fields
        invalid_data = {"user_id": "test"}
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422
        
        # Test invalid age
        invalid_data = {
            "user_id": "test_user",
            "age": 17,  # Below minimum
            "location": "Test City"
        }
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422
        
        # Test age too high
        invalid_data = {
            "user_id": "test_user", 
            "age": 101,  # Above maximum
            "location": "Test City"
        }
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422


@pytest.mark.integration
class TestFullAPIWorkflow:
    """Integration tests for complete API workflows."""
    
    @patch('main.predictor')
    @patch('main.feature_engineer')
    def test_complete_prediction_workflow(self, mock_fe, mock_predictor, client):
        """Test complete prediction workflow from API to response."""
        # Setup mocks
        mock_predictor.loaded = True
        mock_fe.fitted = True
        
        customer_data = {
            "user_id": "integration_test_user",
            "age": 30,
            "location": "Austin, TX",
            "music_preferences": "country,rock",
            "food_preferences": "bbq,beer",
            "sports_interests": "football,baseball",
            "data_source": "api"
        }
        
        # Mock feature engineering
        transformed_data = pd.DataFrame([customer_data])
        mock_fe.transform.return_value = transformed_data
        
        # Mock prediction
        prediction_result = pd.DataFrame({
            'user_id': ['integration_test_user'],
            'segment': [2],
            'segment_label': ['Sports Fans'],
            'engagement_probability': [0.80],
            'engagement_tier': ['High']
        })
        mock_predictor.predict_full_customer_profile.return_value = prediction_result
        
        # Make API call
        response = client.post("/predict", json=customer_data)
        
        # Verify response
        assert response.status_code == 200
        data = response.json()
        
        assert data["user_id"] == "integration_test_user"
        assert data["segment"] == 2
        assert data["segment_label"] == "Sports Fans"
        assert data["engagement_probability"] == 0.80
        assert data["engagement_tier"] == "High"
        
        # Verify mocks were called correctly
        mock_fe.transform.assert_called_once()
        mock_predictor.predict_full_customer_profile.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__]) 