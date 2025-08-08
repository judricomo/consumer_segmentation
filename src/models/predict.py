"""
Prediction module for beer customer segmentation.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


class CustomerSegmentationPredictor:
    """Handles predictions using trained segmentation models."""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.clustering_model = None
        self.classification_model = None
        self.feature_engineer = None
        self.loaded = False
    
    def load_models(self):
        """Load trained models from disk."""
        logger.info("Loading trained models")
        
        # Load clustering model
        clustering_path = self.model_dir / "clustering_model.joblib"
        if clustering_path.exists():
            self.clustering_model = joblib.load(clustering_path)
            logger.info("Loaded clustering model")
        
        # Load classification model
        classification_path = self.model_dir / "xgboost_model.joblib"
        if classification_path.exists():
            self.classification_model = joblib.load(classification_path)
            logger.info("Loaded classification model")
        
        self.loaded = True
    
    def predict_segments(self, X: pd.DataFrame) -> np.ndarray:
        """Predict customer segments."""
        if not self.loaded:
            self.load_models()
        
        if self.clustering_model is None:
            raise ValueError("Clustering model not loaded")
        
        segments = self.clustering_model.predict(X)
        logger.info(f"Predicted segments for {len(X)} customers")
        return segments
    
    def predict_engagement_probability(self, X: pd.DataFrame) -> np.ndarray:
        """Predict campaign engagement probability."""
        if not self.loaded:
            self.load_models()
        
        if self.classification_model is None:
            raise ValueError("Classification model not loaded")
        
        probabilities = self.classification_model.predict_proba(X)[:, 1]
        logger.info(f"Predicted engagement probabilities for {len(X)} customers")
        return probabilities
    
    def predict_full_customer_profile(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate complete customer predictions including segments and engagement."""
        segments = self.predict_segments(X)
        engagement_probs = self.predict_engagement_probability(X)
        
        results = pd.DataFrame({
            'user_id': X.index if 'user_id' not in X.columns else X['user_id'],
            'segment': segments,
            'engagement_probability': engagement_probs
        })
        
        # Add segment labels
        segment_labels = {
            0: 'Young Music Lovers',
            1: 'Food Enthusiasts', 
            2: 'Sports Fans',
            3: 'Mature Diverse'
        }
        results['segment_label'] = results['segment'].map(segment_labels)
        
        # Add engagement tiers
        results['engagement_tier'] = pd.cut(
            results['engagement_probability'],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low', 'Medium', 'High']
        )
        
        return results
    
    def get_top_engagement_candidates(self, X: pd.DataFrame, top_n: int = 100) -> pd.DataFrame:
        """Get top N customers most likely to engage with campaigns."""
        predictions = self.predict_full_customer_profile(X)
        top_candidates = predictions.nlargest(top_n, 'engagement_probability')
        
        logger.info(f"Identified {len(top_candidates)} top engagement candidates")
        return top_candidates
    
    def segment_analysis(self, X: pd.DataFrame) -> Dict:
        """Analyze segment distributions and characteristics."""
        predictions = self.predict_full_customer_profile(X)
        
        analysis = {
            'segment_distribution': predictions['segment_label'].value_counts().to_dict(),
            'engagement_by_segment': predictions.groupby('segment_label')['engagement_probability'].mean().to_dict(),
            'total_customers': len(predictions),
            'high_engagement_count': len(predictions[predictions['engagement_tier'] == 'High'])
        }
        
        logger.info(f"Segment analysis completed for {analysis['total_customers']} customers")
        return analysis


def batch_predict(input_path: str, output_path: str, model_dir: str = "models"):
    """Run batch predictions on a dataset."""
    logger.info(f"Starting batch prediction on {input_path}")
    
    # Load data
    if input_path.endswith('.parquet'):
        data = pd.read_parquet(input_path)
    else:
        data = pd.read_csv(input_path)
    
    # Initialize predictor
    predictor = CustomerSegmentationPredictor(model_dir)
    
    # Generate predictions
    results = predictor.predict_full_customer_profile(data)
    
    # Save results
    if output_path.endswith('.parquet'):
        results.to_parquet(output_path, index=False)
    else:
        results.to_csv(output_path, index=False)
    
    logger.info(f"Batch predictions saved to {output_path}")
    return results


if __name__ == "__main__":
    # Example usage
    predictor = CustomerSegmentationPredictor()
    
    # Mock data
    mock_data = pd.DataFrame({
        'user_id': range(100),
        'age': np.random.randint(18, 65, 100),
        'feature_1': np.random.randn(100),
        'feature_2': np.random.randn(100)
    })
    
    # Make predictions
    try:
        results = predictor.predict_full_customer_profile(mock_data)
        print("Prediction results:")
        print(results.head())
        
        analysis = predictor.segment_analysis(mock_data)
        print("\nSegment analysis:")
        print(analysis)
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}") 