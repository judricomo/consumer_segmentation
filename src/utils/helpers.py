"""
Utility functions for beer customer segmentation project.
"""

import pandas as pd
import numpy as np
import logging
import yaml
import json
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Set up logging configuration."""
    level = getattr(logging, log_level.upper())
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            config = yaml.safe_load(f)
        else:
            config = json.load(f)
    return config


def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate that dataframe has required columns."""
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    return True


def clean_text_preferences(text: str) -> str:
    """Clean and standardize preference text data."""
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to lowercase and strip whitespace
    cleaned = str(text).lower().strip()
    
    # Remove common noise words
    noise_words = ['and', 'or', 'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'with']
    words = cleaned.split(',')
    cleaned_words = []
    
    for word in words:
        word = word.strip()
        if word and word not in noise_words:
            cleaned_words.append(word)
    
    return ','.join(cleaned_words)


def calculate_customer_lifetime_value(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate customer lifetime value metrics."""
    df = df.copy()
    
    # Group by customer
    customer_metrics = df.groupby('user_id').agg({
        'interaction_date': ['count', 'min', 'max'],
        'engagement_score': ['mean', 'sum'] if 'engagement_score' in df.columns else 'count'
    })
    
    # Flatten column names
    customer_metrics.columns = ['_'.join(col).strip() for col in customer_metrics.columns]
    
    # Calculate recency, frequency, monetary (RFM-like) metrics
    reference_date = df['interaction_date'].max()
    
    customer_metrics['recency_days'] = (
        reference_date - customer_metrics['interaction_date_max']
    ).dt.days
    
    customer_metrics['frequency'] = customer_metrics['interaction_date_count']
    
    if 'engagement_score_mean' in customer_metrics.columns:
        customer_metrics['avg_engagement'] = customer_metrics['engagement_score_mean']
    
    return customer_metrics.reset_index()


def create_segment_profiles(df: pd.DataFrame, segment_col: str = 'segment') -> Dict:
    """Create detailed profiles for each customer segment."""
    profiles = {}
    
    for segment in df[segment_col].unique():
        segment_data = df[df[segment_col] == segment]
        
        profile = {
            'size': len(segment_data),
            'percentage': len(segment_data) / len(df) * 100,
            'demographics': {},
            'preferences': {},
            'behavior': {}
        }
        
        # Demographics
        if 'age' in segment_data.columns:
            profile['demographics']['avg_age'] = segment_data['age'].mean()
            profile['demographics']['age_std'] = segment_data['age'].std()
        
        if 'location' in segment_data.columns:
            profile['demographics']['top_locations'] = segment_data['location'].value_counts().head().to_dict()
        
        # Preferences
        for pref_col in ['music_preferences', 'food_preferences', 'sports_interests']:
            if pref_col in segment_data.columns:
                # Extract most common preferences
                all_prefs = segment_data[pref_col].dropna().str.split(',').explode()
                top_prefs = all_prefs.value_counts().head().to_dict()
                profile['preferences'][pref_col] = top_prefs
        
        # Behavior
        if 'engagement_probability' in segment_data.columns:
            profile['behavior']['avg_engagement_prob'] = segment_data['engagement_probability'].mean()
        
        if 'total_interactions' in segment_data.columns:
            profile['behavior']['avg_interactions'] = segment_data['total_interactions'].mean()
        
        profiles[f'segment_{segment}'] = profile
    
    return profiles


def generate_targeting_recommendations(segment_profiles: Dict) -> Dict:
    """Generate marketing targeting recommendations based on segment profiles."""
    recommendations = {}
    
    for segment_name, profile in segment_profiles.items():
        rec = {
            'priority': 'high' if profile.get('behavior', {}).get('avg_engagement_prob', 0) > 0.6 else 'medium',
            'audience_size': profile['size'],
            'targeting_strategy': [],
            'messaging_themes': [],
            'channel_recommendations': []
        }
        
        # Engagement-based recommendations
        engagement = profile.get('behavior', {}).get('avg_engagement_prob', 0)
        if engagement > 0.7:
            rec['targeting_strategy'].append('Premium targeting - high conversion expected')
            rec['channel_recommendations'].extend(['Facebook Custom Audiences', 'Google Ads'])
        elif engagement > 0.4:
            rec['targeting_strategy'].append('Standard targeting with A/B testing')
            rec['channel_recommendations'].extend(['Instagram Ads', 'YouTube Ads'])
        else:
            rec['targeting_strategy'].append('Broad awareness campaigns')
            rec['channel_recommendations'].extend(['Display Network', 'Social Media Organic'])
        
        # Preference-based messaging
        preferences = profile.get('preferences', {})
        for pref_type, prefs in preferences.items():
            if prefs:
                top_pref = list(prefs.keys())[0]
                if pref_type == 'music_preferences':
                    rec['messaging_themes'].append(f'Music-focused: {top_pref}')
                elif pref_type == 'food_preferences':
                    rec['messaging_themes'].append(f'Food pairing: {top_pref}')
                elif pref_type == 'sports_interests':
                    rec['messaging_themes'].append(f'Sports sponsorship: {top_pref}')
        
        recommendations[segment_name] = rec
    
    return recommendations


def export_results_for_marketing(predictions_df: pd.DataFrame, 
                                segment_profiles: Dict,
                                recommendations: Dict,
                                output_dir: str):
    """Export results in marketing-friendly formats."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Export audience lists for each segment
    for segment in predictions_df['segment'].unique():
        segment_customers = predictions_df[predictions_df['segment'] == segment]
        
        # High engagement customers for this segment
        high_engagement = segment_customers[
            segment_customers['engagement_tier'] == 'High'
        ]
        
        # Save audience list
        audience_file = output_path / f'segment_{segment}_high_engagement_audience.csv'
        high_engagement[['user_id', 'engagement_probability']].to_csv(
            audience_file, index=False
        )
    
    # Export segment profiles
    profiles_file = output_path / 'segment_profiles.json'
    with open(profiles_file, 'w') as f:
        json.dump(segment_profiles, f, indent=2, default=str)
    
    # Export recommendations
    recommendations_file = output_path / 'targeting_recommendations.json'
    with open(recommendations_file, 'w') as f:
        json.dump(recommendations, f, indent=2, default=str)
    
    # Export summary statistics
    summary = {
        'total_customers': len(predictions_df),
        'segments': len(predictions_df['segment'].unique()),
        'high_engagement_customers': len(predictions_df[predictions_df['engagement_tier'] == 'High']),
        'export_date': datetime.now().isoformat()
    }
    
    summary_file = output_path / 'export_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Marketing exports saved to {output_dir}")


def monitor_data_drift(current_data: pd.DataFrame, 
                      reference_data: pd.DataFrame,
                      numerical_columns: List[str]) -> Dict:
    """Monitor for data drift in numerical features."""
    drift_metrics = {}
    
    for col in numerical_columns:
        if col in current_data.columns and col in reference_data.columns:
            # Calculate statistical measures
            current_mean = current_data[col].mean()
            reference_mean = reference_data[col].mean()
            
            current_std = current_data[col].std()
            reference_std = reference_data[col].std()
            
            # Calculate drift metrics
            mean_drift = abs(current_mean - reference_mean) / reference_std
            std_drift = abs(current_std - reference_std) / reference_std
            
            drift_metrics[col] = {
                'mean_drift': mean_drift,
                'std_drift': std_drift,
                'drift_detected': mean_drift > 2 or std_drift > 0.5,  # Threshold-based detection
                'current_mean': current_mean,
                'reference_mean': reference_mean
            }
    
    return drift_metrics 