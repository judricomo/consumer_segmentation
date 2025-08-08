"""
FastAPI application for beer customer segmentation model serving.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
import asyncio
from datetime import datetime

# Import custom modules (adjust paths as needed)
import sys
sys.path.append('../../src')
from models.predict import CustomerSegmentationPredictor
from features.build_features import FeatureEngineer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Beer Customer Segmentation API",
    description="API for predicting customer segments and engagement probabilities",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instances
predictor = None
feature_engineer = None

# Pydantic models for API
class CustomerData(BaseModel):
    user_id: str
    age: int = Field(..., ge=18, le=100)
    location: str
    music_preferences: Optional[str] = ""
    food_preferences: Optional[str] = ""
    sports_interests: Optional[str] = ""
    data_source: str = "api"

class BatchCustomerData(BaseModel):
    customers: List[CustomerData]

class PredictionResponse(BaseModel):
    user_id: str
    segment: int
    segment_label: str
    engagement_probability: float
    engagement_tier: str

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_customers: int
    processing_time_ms: float

class SegmentAnalysisResponse(BaseModel):
    segment_distribution: Dict[str, int]
    engagement_by_segment: Dict[str, float]
    total_customers: int
    high_engagement_count: int

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    feature_engineer_loaded: bool
    timestamp: str

@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    global predictor, feature_engineer
    
    try:
        logger.info("Loading models...")
        
        # Initialize predictor
        predictor = CustomerSegmentationPredictor(model_dir="../../models")
        predictor.load_models()
        
        # Initialize feature engineer
        feature_engineer = FeatureEngineer()
        # In production, load fitted feature engineer from disk
        
        logger.info("Models loaded successfully")
        
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        # In production, you might want to fail startup here
        # raise e

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None and predictor.loaded,
        feature_engineer_loaded=feature_engineer is not None,
        timestamp=datetime.now().isoformat()
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check."""
    return HealthResponse(
        status="healthy" if predictor and predictor.loaded else "unhealthy",
        model_loaded=predictor is not None and predictor.loaded,
        feature_engineer_loaded=feature_engineer is not None,
        timestamp=datetime.now().isoformat()
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_single_customer(customer: CustomerData):
    """Predict segment and engagement for a single customer."""
    if not predictor or not predictor.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([customer.dict()])
        
        # Feature engineering
        if feature_engineer:
            df = feature_engineer.transform(df)
        
        # Get predictions
        results = predictor.predict_full_customer_profile(df)
        
        # Return first (and only) result
        result = results.iloc[0]
        return PredictionResponse(
            user_id=result['user_id'],
            segment=int(result['segment']),
            segment_label=result['segment_label'],
            engagement_probability=float(result['engagement_probability']),
            engagement_tier=result['engagement_tier']
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_customers(batch_data: BatchCustomerData):
    """Predict segments and engagement for multiple customers."""
    if not predictor or not predictor.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    start_time = datetime.now()
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([customer.dict() for customer in batch_data.customers])
        
        # Feature engineering
        if feature_engineer:
            df = feature_engineer.transform(df)
        
        # Get predictions
        results = predictor.predict_full_customer_profile(df)
        
        # Convert to response format
        predictions = []
        for _, row in results.iterrows():
            predictions.append(PredictionResponse(
                user_id=row['user_id'],
                segment=int(row['segment']),
                segment_label=row['segment_label'],
                engagement_probability=float(row['engagement_probability']),
                engagement_tier=row['engagement_tier']
            ))
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/analyze/segments", response_model=SegmentAnalysisResponse)
async def analyze_segments(batch_data: BatchCustomerData):
    """Analyze segment distribution and characteristics."""
    if not predictor or not predictor.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([customer.dict() for customer in batch_data.customers])
        
        # Feature engineering
        if feature_engineer:
            df = feature_engineer.transform(df)
        
        # Get analysis
        analysis = predictor.segment_analysis(df)
        
        return SegmentAnalysisResponse(**analysis)
        
    except Exception as e:
        logger.error(f"Segment analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Segment analysis failed: {str(e)}")

@app.get("/segments/top-engagement/{top_n}")
async def get_top_engagement_candidates(top_n: int = 100):
    """Get top N customers with highest engagement probability from recent predictions."""
    # This would typically query a database of recent predictions
    # For demo purposes, return a mock response
    return {
        "message": f"Top {top_n} engagement candidates",
        "note": "This endpoint would return the highest probability customers from recent predictions"
    }

@app.post("/retrain")
async def trigger_retrain(background_tasks: BackgroundTasks):
    """Trigger model retraining (async)."""
    
    def retrain_models():
        """Background task for model retraining."""
        logger.info("Starting model retraining...")
        # In production, this would trigger your training pipeline
        # e.g., submit a job to Cloud ML Engine, Kubeflow, etc.
        
    background_tasks.add_task(retrain_models)
    
    return {
        "message": "Model retraining triggered",
        "status": "processing"
    }

@app.get("/metrics")
async def get_model_metrics():
    """Get model performance metrics."""
    # In production, this would return actual metrics from model monitoring
    return {
        "clustering_silhouette_score": 0.65,
        "classification_accuracy": 0.82,
        "classification_roc_auc": 0.89,
        "last_updated": datetime.now().isoformat(),
        "data_drift_detected": False
    }

# Example usage and testing
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 