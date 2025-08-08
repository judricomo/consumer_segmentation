"""
Feature engineering module for beer customer segmentation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering for customer segmentation."""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.fitted = False
    
    def create_demographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create demographic features from user data."""
        df = df.copy()
        
        # Age groups
        df['age_group'] = pd.cut(df['age'], 
                               bins=[0, 25, 35, 45, 55, 100], 
                               labels=['18-25', '26-35', '36-45', '46-55', '55+'])
        
        # Location features (assuming location is city,state format)
        if 'location' in df.columns:
            df['city'] = df['location'].str.split(',').str[0]
            df['state'] = df['location'].str.split(',').str[-1].str.strip()
        
        logger.info("Created demographic features")
        return df
    
    def create_preference_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create features from user preferences."""
        df = df.copy()
        
        # Music preference diversity
        if 'music_preferences' in df.columns:
            df['music_diversity'] = df['music_preferences'].str.split(',').str.len()
            df['music_diversity'] = df['music_diversity'].fillna(0)
        
        # Food preference diversity
        if 'food_preferences' in df.columns:
            df['food_diversity'] = df['food_preferences'].str.split(',').str.len()
            df['food_diversity'] = df['food_diversity'].fillna(0)
        
        # Sports interest diversity
        if 'sports_interests' in df.columns:
            df['sports_diversity'] = df['sports_interests'].str.split(',').str.len()
            df['sports_diversity'] = df['sports_diversity'].fillna(0)
        
        # Total interest diversity
        df['total_interests'] = (df.get('music_diversity', 0) + 
                               df.get('food_diversity', 0) + 
                               df.get('sports_diversity', 0))
        
        logger.info("Created preference features")
        return df
    
    def create_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create behavioral features from interaction data."""
        df = df.copy()
        
        # User-level aggregations
        user_features = df.groupby('user_id').agg({
            'interaction_date': ['count', 'min', 'max'],
            'data_source': lambda x: x.nunique()
        }).round(2)
        
        # Flatten column names
        user_features.columns = ['_'.join(col).strip() for col in user_features.columns]
        user_features = user_features.rename(columns={
            'interaction_date_count': 'total_interactions',
            'interaction_date_min': 'first_interaction',
            'interaction_date_max': 'last_interaction',
            'data_source_<lambda>': 'data_source_diversity'
        })
        
        # Calculate days between first and last interaction
        user_features['interaction_span_days'] = (
            user_features['last_interaction'] - user_features['first_interaction']
        ).dt.days
        
        # Calculate interaction frequency
        user_features['interaction_frequency'] = (
            user_features['total_interactions'] / 
            (user_features['interaction_span_days'] + 1)
        )
        
        # Merge back to original dataframe
        df = df.merge(user_features.reset_index(), on='user_id', how='left')
        
        logger.info("Created behavioral features")
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical features for ML models."""
        df = df.copy()
        
        categorical_cols = ['age_group', 'city', 'state', 'data_source']
        
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    le = LabelEncoder()
                    df[f'{col}_encoded'] = le.fit_transform(df[col].fillna('unknown'))
                    self.encoders[col] = le
                else:
                    if col in self.encoders:
                        # Handle unseen categories
                        df[f'{col}_filled'] = df[col].fillna('unknown')
                        mask = df[f'{col}_filled'].isin(self.encoders[col].classes_)
                        df[f'{col}_encoded'] = 0  # default value
                        df.loc[mask, f'{col}_encoded'] = self.encoders[col].transform(
                            df.loc[mask, f'{col}_filled']
                        )
                        df.drop(f'{col}_filled', axis=1, inplace=True)
        
        logger.info("Encoded categorical features")
        return df
    
    def create_preference_embeddings(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Create TF-IDF embeddings for preference text fields."""
        df = df.copy()
        
        text_cols = ['music_preferences', 'food_preferences', 'sports_interests']
        
        for col in text_cols:
            if col in df.columns:
                # Clean and prepare text
                text_data = df[col].fillna('').astype(str)
                
                if fit:
                    vectorizer = TfidfVectorizer(max_features=10, stop_words='english')
                    embeddings = vectorizer.fit_transform(text_data)
                    self.encoders[f'{col}_tfidf'] = vectorizer
                else:
                    if f'{col}_tfidf' in self.encoders:
                        embeddings = self.encoders[f'{col}_tfidf'].transform(text_data)
                
                # Add embeddings as new columns
                if f'{col}_tfidf' in self.encoders:
                    feature_names = [f'{col}_tfidf_{i}' for i in range(embeddings.shape[1])]
                    embedding_df = pd.DataFrame(embeddings.toarray(), columns=feature_names)
                    df = pd.concat([df.reset_index(drop=True), embedding_df], axis=1)
        
        logger.info("Created preference embeddings")
        return df
    
    def scale_numerical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numerical features for ML models."""
        df = df.copy()
        
        numerical_cols = ['age', 'music_diversity', 'food_diversity', 'sports_diversity',
                         'total_interests', 'total_interactions', 'interaction_span_days',
                         'interaction_frequency']
        
        # Add TF-IDF columns to numerical features
        tfidf_cols = [col for col in df.columns if 'tfidf_' in col]
        numerical_cols.extend(tfidf_cols)
        
        # Filter to existing columns
        numerical_cols = [col for col in numerical_cols if col in df.columns]
        
        if numerical_cols:
            if fit:
                scaler = StandardScaler()
                df[numerical_cols] = scaler.fit_transform(df[numerical_cols].fillna(0))
                self.scalers['numerical'] = scaler
            else:
                if 'numerical' in self.scalers:
                    df[numerical_cols] = self.scalers['numerical'].transform(
                        df[numerical_cols].fillna(0)
                    )
        
        logger.info(f"Scaled {len(numerical_cols)} numerical features")
        return df
    
    def get_feature_columns(self) -> List[str]:
        """Get list of all feature columns for ML models."""
        feature_cols = [
            'age', 'age_group_encoded', 'city_encoded', 'state_encoded',
            'music_diversity', 'food_diversity', 'sports_diversity', 'total_interests',
            'total_interactions', 'interaction_span_days', 'interaction_frequency',
            'data_source_diversity', 'data_source_encoded'
        ]
        
        # Add TF-IDF features
        for encoder_name in self.encoders:
            if 'tfidf' in encoder_name:
                vectorizer = self.encoders[encoder_name]
                n_features = len(vectorizer.get_feature_names_out())
                base_name = encoder_name.replace('_tfidf', '')
                feature_cols.extend([f'{base_name}_tfidf_{i}' for i in range(n_features)])
        
        return feature_cols
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit transformers and transform data."""
        logger.info("Fitting feature engineering pipeline")
        
        df = self.create_demographic_features(df)
        df = self.create_preference_features(df)
        df = self.create_behavioral_features(df)
        df = self.encode_categorical_features(df, fit=True)
        df = self.create_preference_embeddings(df, fit=True)
        df = self.scale_numerical_features(df, fit=True)
        
        self.fitted = True
        logger.info("Feature engineering pipeline fitted successfully")
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted transformers."""
        if not self.fitted:
            raise ValueError("FeatureEngineer must be fitted before transform")
        
        logger.info("Transforming data using fitted pipeline")
        
        df = self.create_demographic_features(df)
        df = self.create_preference_features(df)
        df = self.create_behavioral_features(df)
        df = self.encode_categorical_features(df, fit=False)
        df = self.create_preference_embeddings(df, fit=False)
        df = self.scale_numerical_features(df, fit=False)
        
        logger.info("Data transformation completed")
        return df 