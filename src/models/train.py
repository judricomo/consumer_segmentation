"""
Model training module for beer customer segmentation.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score, classification_report
import xgboost as xgb
import joblib
import logging

logger = logging.getLogger(__name__)


class CustomerSegmentationTrainer:
    """Trains clustering and classification models for customer segmentation."""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.clustering_model = None
        self.classification_model = None
    
    def train_clustering_model(self, X: pd.DataFrame, n_clusters: int = 4):
        """Train K-means clustering model."""
        logger.info(f"Training K-means with {n_clusters} clusters")
        
        self.clustering_model = KMeans(n_clusters=n_clusters, random_state=42)
        labels = self.clustering_model.fit_predict(X)
        
        silhouette = silhouette_score(X, labels)
        logger.info(f"Silhouette score: {silhouette:.3f}")
        
        return {'labels': labels, 'silhouette_score': silhouette}
    
    def train_classification_model(self, X: pd.DataFrame, y: pd.Series):
        """Train XGBoost classification model."""
        logger.info("Training XGBoost model")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.classification_model = xgb.XGBClassifier(
            max_depth=6, learning_rate=0.1, n_estimators=100, random_state=42
        )
        self.classification_model.fit(X_train, y_train)
        
        y_pred = self.classification_model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        logger.info(f"Test accuracy: {report['accuracy']:.3f}")
        return report
    
    def save_models(self):
        """Save trained models."""
        if self.clustering_model:
            joblib.dump(self.clustering_model, f"{self.model_dir}/clustering_model.joblib")
        if self.classification_model:
            joblib.dump(self.classification_model, f"{self.model_dir}/xgboost_model.joblib")
        logger.info("Models saved")
    
    def predict_segments(self, X: pd.DataFrame):
        """Predict customer segments."""
        return self.clustering_model.predict(X)
    
    def predict_engagement(self, X: pd.DataFrame):
        """Predict engagement probability."""
        return self.classification_model.predict_proba(X)[:, 1] 