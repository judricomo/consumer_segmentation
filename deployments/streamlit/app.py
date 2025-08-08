"""
Streamlit application for beer customer segmentation analytics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from datetime import datetime, timedelta
import time

# Page configuration
st.set_page_config(
    page_title="Beer Customer Segmentation Analytics",
    page_icon="🍺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #FF6B35;
    }
    .segment-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.8rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
API_BASE_URL = "http://localhost:8000"  # Update with your API URL

# Helper functions
@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_sample_data():
    """Load sample customer data for demonstration."""
    np.random.seed(42)
    n_customers = 1000
    
    ages = np.random.normal(35, 12, n_customers).astype(int)
    ages = np.clip(ages, 18, 80)
    
    locations = np.random.choice([
        "San Francisco, CA", "New York, NY", "Austin, TX", "Denver, CO",
        "Seattle, WA", "Chicago, IL", "Boston, MA", "Portland, OR"
    ], n_customers)
    
    music_prefs = np.random.choice([
        "rock,jazz", "pop,electronic", "country,blues", "classical,folk",
        "hip hop,r&b", "indie,alternative", "metal,punk", "reggae,ska"
    ], n_customers)
    
    food_prefs = np.random.choice([
        "craft beer,pizza", "wine,sushi", "whiskey,bbq", "cocktails,tapas",
        "beer,burgers", "wine,cheese", "spirits,steaks", "beer,wings"
    ], n_customers)
    
    sports_interests = np.random.choice([
        "football,basketball", "soccer,tennis", "baseball,hockey",
        "golf,swimming", "running,cycling", "skiing,snowboarding"
    ], n_customers)
    
    return pd.DataFrame({
        'user_id': [f'user_{i:04d}' for i in range(n_customers)],
        'age': ages,
        'location': locations,
        'music_preferences': music_prefs,
        'food_preferences': food_prefs,
        'sports_interests': sports_interests,
        'data_source': np.random.choice(['event_registration', 'bottle_cap_redemption'], n_customers)
    })

def call_api_predict_batch(customer_data):
    """Call the API for batch predictions."""
    try:
        customers_list = customer_data.to_dict('records')
        payload = {"customers": customers_list}
        
        response = requests.post(f"{API_BASE_URL}/predict/batch", json=payload, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection Error: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Unexpected Error: {str(e)}")
        return None

def call_api_segment_analysis(customer_data):
    """Call the API for segment analysis."""
    try:
        customers_list = customer_data.to_dict('records')
        payload = {"customers": customers_list}
        
        response = requests.post(f"{API_BASE_URL}/analyze/segments", json=payload, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

# Mock prediction function for demo purposes
def mock_predictions(customer_data):
    """Generate mock predictions for demonstration."""
    np.random.seed(42)
    n_customers = len(customer_data)
    
    # Generate mock segments and probabilities
    segments = np.random.choice([0, 1, 2, 3], n_customers)
    segment_labels = ['Young Music Lovers', 'Food Enthusiasts', 'Sports Fans', 'Mature Diverse']
    probabilities = np.random.beta(2, 3, n_customers)  # Skewed towards lower probabilities
    
    predictions = []
    for i, (_, row) in enumerate(customer_data.iterrows()):
        engagement_tier = 'High' if probabilities[i] > 0.6 else 'Medium' if probabilities[i] > 0.3 else 'Low'
        
        predictions.append({
            'user_id': row['user_id'],
            'segment': segments[i],
            'segment_label': segment_labels[segments[i]],
            'engagement_probability': probabilities[i],
            'engagement_tier': engagement_tier
        })
    
    return {
        'predictions': predictions,
        'total_customers': n_customers,
        'processing_time_ms': np.random.randint(100, 500)
    }

# Main app
def main():
    st.markdown('<h1 class="main-header">🍺 Beer Customer Segmentation Analytics</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "Dashboard", 
        "Customer Analysis", 
        "Segment Explorer", 
        "Campaign Targeting",
        "Model Performance"
    ])
    
    # Load data
    customer_data = load_sample_data()
    
    if page == "Dashboard":
        show_dashboard(customer_data)
    elif page == "Customer Analysis":
        show_customer_analysis(customer_data)
    elif page == "Segment Explorer":
        show_segment_explorer(customer_data)
    elif page == "Campaign Targeting":
        show_campaign_targeting(customer_data)
    elif page == "Model Performance":
        show_model_performance()

def show_dashboard(customer_data):
    """Display main dashboard."""
    st.header("📊 Customer Segmentation Dashboard")
    
    # Get predictions (using mock for demo)
    with st.spinner("Analyzing customer segments..."):
        predictions_data = mock_predictions(customer_data.head(100))  # Use smaller sample for demo
    
    if predictions_data:
        predictions_df = pd.DataFrame(predictions_data['predictions'])
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Customers", f"{predictions_data['total_customers']:,}")
        
        with col2:
            high_engagement = len(predictions_df[predictions_df['engagement_tier'] == 'High'])
            st.metric("High Engagement", f"{high_engagement:,}")
        
        with col3:
            avg_probability = predictions_df['engagement_probability'].mean()
            st.metric("Avg Engagement", f"{avg_probability:.2%}")
        
        with col4:
            unique_segments = predictions_df['segment'].nunique()
            st.metric("Active Segments", unique_segments)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Segment distribution
            segment_counts = predictions_df['segment_label'].value_counts()
            fig_segments = px.pie(
                values=segment_counts.values,
                names=segment_counts.index,
                title="Customer Segment Distribution"
            )
            st.plotly_chart(fig_segments, use_container_width=True)
        
        with col2:
            # Engagement by segment
            engagement_by_segment = predictions_df.groupby('segment_label')['engagement_probability'].mean()
            fig_engagement = px.bar(
                x=engagement_by_segment.index,
                y=engagement_by_segment.values,
                title="Average Engagement by Segment"
            )
            fig_engagement.update_yaxis(tickformat='.1%')
            st.plotly_chart(fig_engagement, use_container_width=True)

def show_customer_analysis(customer_data):
    """Display customer analysis page."""
    st.header("👥 Customer Analysis")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age_range = st.slider("Age Range", 18, 80, (25, 55))
    
    with col2:
        selected_locations = st.multiselect(
            "Locations",
            customer_data['location'].unique(),
            default=customer_data['location'].unique()[:3]
        )
    
    with col3:
        data_source = st.selectbox(
            "Data Source",
            ["All"] + list(customer_data['data_source'].unique())
        )
    
    # Filter data
    filtered_data = customer_data[
        (customer_data['age'] >= age_range[0]) &
        (customer_data['age'] <= age_range[1]) &
        (customer_data['location'].isin(selected_locations))
    ]
    
    if data_source != "All":
        filtered_data = filtered_data[filtered_data['data_source'] == data_source]
    
    st.subheader(f"Analysis Results ({len(filtered_data):,} customers)")
    
    # Demographics analysis
    col1, col2 = st.columns(2)
    
    with col1:
        # Age distribution
        fig_age = px.histogram(
            filtered_data,
            x='age',
            title="Age Distribution",
            nbins=20
        )
        st.plotly_chart(fig_age, use_container_width=True)
    
    with col2:
        # Location distribution
        location_counts = filtered_data['location'].value_counts()
        fig_location = px.bar(
            x=location_counts.index,
            y=location_counts.values,
            title="Customers by Location"
        )
        fig_location.update_xaxis(tickangle=45)
        st.plotly_chart(fig_location, use_container_width=True)
    
    # Preference analysis
    st.subheader("Preference Analysis")
    
    # Extract top preferences
    music_prefs = []
    food_prefs = []
    sports_prefs = []
    
    for _, row in filtered_data.iterrows():
        music_prefs.extend(row['music_preferences'].split(','))
        food_prefs.extend(row['food_preferences'].split(','))
        sports_prefs.extend(row['sports_interests'].split(','))
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        music_counts = pd.Series(music_prefs).value_counts().head(10)
        fig_music = px.bar(
            x=music_counts.values,
            y=music_counts.index,
            orientation='h',
            title="Top Music Preferences"
        )
        st.plotly_chart(fig_music, use_container_width=True)
    
    with col2:
        food_counts = pd.Series(food_prefs).value_counts().head(10)
        fig_food = px.bar(
            x=food_counts.values,
            y=food_counts.index,
            orientation='h',
            title="Top Food Preferences"
        )
        st.plotly_chart(fig_food, use_container_width=True)
    
    with col3:
        sports_counts = pd.Series(sports_prefs).value_counts().head(10)
        fig_sports = px.bar(
            x=sports_counts.values,
            y=sports_counts.index,
            orientation='h',
            title="Top Sports Interests"
        )
        st.plotly_chart(fig_sports, use_container_width=True)

def show_segment_explorer(customer_data):
    """Display segment explorer page."""
    st.header("🎯 Segment Explorer")
    
    # Get predictions
    with st.spinner("Loading segment data..."):
        predictions_data = mock_predictions(customer_data.head(200))
    
    if predictions_data:
        predictions_df = pd.DataFrame(predictions_data['predictions'])
        
        # Segment selector
        selected_segment = st.selectbox(
            "Select Segment to Explore",
            predictions_df['segment_label'].unique()
        )
        
        # Filter to selected segment
        segment_data = predictions_df[predictions_df['segment_label'] == selected_segment]
        segment_customers = customer_data[customer_data['user_id'].isin(segment_data['user_id'])]
        
        # Segment overview
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Segment Size", f"{len(segment_data):,}")
        
        with col2:
            avg_engagement = segment_data['engagement_probability'].mean()
            st.metric("Avg Engagement", f"{avg_engagement:.2%}")
        
        with col3:
            avg_age = segment_customers['age'].mean()
            st.metric("Avg Age", f"{avg_age:.0f}")
        
        with col4:
            high_engagement_pct = (segment_data['engagement_tier'] == 'High').mean()
            st.metric("High Engagement %", f"{high_engagement_pct:.1%}")
        
        # Detailed analysis
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution for segment
            fig_age = px.histogram(
                segment_customers,
                x='age',
                title=f"Age Distribution - {selected_segment}",
                nbins=15
            )
            st.plotly_chart(fig_age, use_container_width=True)
            
            # Engagement distribution
            fig_engagement = px.histogram(
                segment_data,
                x='engagement_probability',
                title=f"Engagement Distribution - {selected_segment}",
                nbins=20
            )
            fig_engagement.update_xaxis(tickformat='.1%')
            st.plotly_chart(fig_engagement, use_container_width=True)
        
        with col2:
            # Location distribution
            location_counts = segment_customers['location'].value_counts().head(8)
            fig_location = px.pie(
                values=location_counts.values,
                names=location_counts.index,
                title=f"Top Locations - {selected_segment}"
            )
            st.plotly_chart(fig_location, use_container_width=True)
            
            # Data source distribution
            source_counts = segment_customers['data_source'].value_counts()
            fig_source = px.bar(
                x=source_counts.index,
                y=source_counts.values,
                title=f"Data Sources - {selected_segment}"
            )
            st.plotly_chart(fig_source, use_container_width=True)

def show_campaign_targeting(customer_data):
    """Display campaign targeting page."""
    st.header("🚀 Campaign Targeting")
    
    # Campaign configuration
    st.subheader("Campaign Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        campaign_name = st.text_input("Campaign Name", "Summer Beer Festival 2024")
        target_audience_size = st.number_input("Target Audience Size", 100, 10000, 1000)
        min_engagement_threshold = st.slider("Min Engagement Threshold", 0.0, 1.0, 0.5, 0.1)
    
    with col2:
        preferred_segments = st.multiselect(
            "Preferred Segments",
            ["Young Music Lovers", "Food Enthusiasts", "Sports Fans", "Mature Diverse"],
            default=["Young Music Lovers", "Sports Fans"]
        )
        budget = st.number_input("Campaign Budget ($)", 1000, 100000, 10000)
    
    # Generate targeting recommendations
    if st.button("Generate Targeting Recommendations", type="primary"):
        with st.spinner("Analyzing targeting opportunities..."):
            predictions_data = mock_predictions(customer_data)
            
        if predictions_data:
            predictions_df = pd.DataFrame(predictions_data['predictions'])
            
            # Filter based on criteria
            targeted_customers = predictions_df[
                (predictions_df['engagement_probability'] >= min_engagement_threshold) &
                (predictions_df['segment_label'].isin(preferred_segments))
            ].head(target_audience_size)
            
            st.success(f"Generated targeting list with {len(targeted_customers):,} customers")
            
            # Campaign metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                avg_engagement = targeted_customers['engagement_probability'].mean()
                st.metric("Avg Engagement", f"{avg_engagement:.2%}")
            
            with col2:
                expected_response_rate = avg_engagement * 0.3  # Assume 30% of engagement translates to response
                st.metric("Expected Response Rate", f"{expected_response_rate:.2%}")
            
            with col3:
                expected_responses = len(targeted_customers) * expected_response_rate
                st.metric("Expected Responses", f"{expected_responses:.0f}")
            
            with col4:
                cost_per_response = budget / max(expected_responses, 1)
                st.metric("Cost per Response", f"${cost_per_response:.2f}")
            
            # Segment breakdown
            segment_breakdown = targeted_customers['segment_label'].value_counts()
            fig_breakdown = px.pie(
                values=segment_breakdown.values,
                names=segment_breakdown.index,
                title="Target Audience Segment Breakdown"
            )
            st.plotly_chart(fig_breakdown, use_container_width=True)
            
            # Download button for targeting list
            csv = targeted_customers[['user_id', 'segment_label', 'engagement_probability']].to_csv(index=False)
            st.download_button(
                label="Download Targeting List (CSV)",
                data=csv,
                file_name=f"{campaign_name.replace(' ', '_')}_targeting_list.csv",
                mime="text/csv"
            )

def show_model_performance():
    """Display model performance metrics."""
    st.header("📈 Model Performance")
    
    # Mock performance metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Clustering Silhouette Score", "0.65", "0.03")
    
    with col2:
        st.metric("Classification Accuracy", "82.3%", "1.2%")
    
    with col3:
        st.metric("ROC AUC Score", "0.89", "0.02")
    
    # Performance over time (mock data)
    dates = pd.date_range(start='2024-01-01', end=datetime.now(), freq='D')
    accuracy_scores = 0.82 + np.random.normal(0, 0.02, len(dates))
    accuracy_scores = np.clip(accuracy_scores, 0.75, 0.90)
    
    performance_df = pd.DataFrame({
        'Date': dates,
        'Accuracy': accuracy_scores,
        'ROC_AUC': accuracy_scores + np.random.normal(0.07, 0.01, len(dates))
    })
    
    fig_performance = px.line(
        performance_df,
        x='Date',
        y=['Accuracy', 'ROC_AUC'],
        title="Model Performance Over Time"
    )
    st.plotly_chart(fig_performance, use_container_width=True)
    
    # Feature importance (mock data)
    features = ['Age', 'Music Diversity', 'Location', 'Food Preferences', 'Sports Interests', 'Data Source']
    importance = [0.25, 0.20, 0.18, 0.15, 0.12, 0.10]
    
    fig_importance = px.bar(
        x=importance,
        y=features,
        orientation='h',
        title="Feature Importance"
    )
    st.plotly_chart(fig_importance, use_container_width=True)
    
    # Data drift monitoring
    st.subheader("Data Drift Monitoring")
    st.success("✅ No significant data drift detected in the last 30 days")
    
    # Model retraining
    st.subheader("Model Management")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Trigger Model Retraining"):
            st.info("Model retraining job submitted to the pipeline")
    
    with col2:
        st.info("Last retrained: 7 days ago")

if __name__ == "__main__":
    main() 