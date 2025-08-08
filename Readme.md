# Customer Segmentation for Beer Campaigns

## Project Overview

This repository implements an MLOps pipeline for segmenting potential beer consumers based on digital event registrations and bottle-cap redemption data. We apply clustering to uncover user segments (e.g., age groups and interests like music, food, sports) and then train an XGBoost model to predict each user’s probability of engaging with a new marketing campaign. The goal is to empower the marketing team to optimize ad spend by targeting high-likelihood users within each segment.

## Business Case

The brewery’s marketing team faces high variability in campaign performance and rising costs for digital advertising on social platforms. By identifying and targeting specific consumer segments—rather than broad, undifferentiated audiences—the team can allocate budget more efficiently, improve click-through and conversion rates, and increase return on ad spend (ROAS). This approach reduces wasted impressions on unlikely converters and focuses resources on groups with demonstrated interest, ultimately driving higher attendance at sponsored events and boosting sales of promoted beer brands.

## Problem Statement

1. **Data Sources**

   * **Event Registrations**: Users sign up via digital marketing campaigns promoting events, providing demographics (age, location) and interests (music genres, food preferences, sports).
   * **Bottle-cap Redemptions**: Consumers enter unique codes from bottle caps to redeem prizes, registering on the same platform and supplying similar demographic and interest data.

2. **Challenges**

   * **Heterogeneous Data**: Multiple input channels with varying formats and missing values.
   * **Scalability**: Millions of records streaming in from ongoing campaigns require automated ingestion and processing.
   * **Segment Validation**: Defining meaningful clusters that align with marketing objectives and can be effectively targeted by ad platforms.
   * **Prediction Accuracy**: Estimating individual interaction probabilities within clusters to refine targeting lists.

3. **Approach**

   * **Clustering**: Use unsupervised algorithms (e.g., K-Means, Gaussian Mixture) to group users by demographic and interest features into 4+ distinct segments.
   * **Scoring**: Train an XGBoost classifier on labeled interaction data to predict the likelihood of each user engaging with a campaign.
   * **Integration**: Output segment and score to marketing platforms (e.g., Facebook Custom Audiences, YouTube) for lookalike expansion and precision targeting.

## Technology Stack

* **ETL & Orchestration**: Cloud Composer (GCP)
* **Data Warehouse**: BigQuery
* **Feature Store**: Vertex AI Feature Store
* **Development Environment**: Vertex AI Workbench Notebooks
* **Artifact Repository**: JFrog Artifactory
* **Code Repository**: GitHub
* **Continuous Integration & Deployment**: GitHub Actions
* **Model Registry**: MLflow (GCP SQL + Cloud Run)
* **Model Deployment**: FastAPI on GKE
* **Kubernetes Infrastructure Observability**: Grafana & ELK Stack
* **Front-end for Marketing Users**: Streamlit (deployed on GCP Cloud Run)
* **Security & Quality Checks**: SonarCloud, Snyk, Checkmarx
* **Batch Predictions**: Managed flows within the model deployment pipeline
* **ML Observability & Dashboards**: Custom Streamlit application

## Key Components

* **Data Ingestion & Processing**: Cloud Composer DAGs load raw data into BigQuery.
* **Feature Engineering**: Build and store features in Vertex AI Feature Store.
* **Exploratory Data Analysis**: Jupyter notebooks under `notebooks/` for cleaning, visualization, and feature insights.
* **Model Training & Evaluation**: Scripts in `src/models/` for clustering and XGBoost scoring.
* **Model Registry & Tracking**: MLflow tracks experiments and registers model artifacts.
* **Deployment & Serving**: FastAPI application containerized on GKE, serving real-time predictions.
* **Batch Scoring**: Scheduled flows trigger batch predictions via the deployment pipeline.
* **Observability & Monitoring**: Grafana dashboards and ELK logs monitor Kubernetes clusters and API performance.
* **Front-end Application**: Streamlit app for marketing users to explore segments and scores.
* **Security & Code Quality**: Static analysis with SonarCloud, dependency scanning with Snyk, and vulnerability checks with Checkmarx.

## Repository Structure

```
.
├── README.md
├── .gitignore
├── environment.yml
├── requirements.txt
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model_experimentation.ipynb
├── src/
│   ├── data/
│   │   └── ingestion.py
│   ├── features/
│   │   └── build_features.py
│   ├── models/
│   │   ├── train.py
│   │   └── predict.py
│   └── utils/
│       └── helpers.py
├── pipelines/
│   ├── etl/
│   │   └── cloud_composer_dags/
│   ├── training/
│   ├── inference/
│   └── orchestration/
├── models/
│   └── xgboost_segmentation.joblib
├── deployments/
│   ├── k8s/
│   └── fastapi/
├── tests/
│   ├── unit/
│   └── integration/
└── .github/
    └── workflows/
        └── ci-cd.yml
```

## Getting Started

### Prerequisites

* Python 3.8+
* Conda
* GCP Project with appropriate IAM roles
* gcloud CLI configured
* Access to BigQuery, Cloud Composer, Vertex AI, GKE, Cloud Run

### Installation

1. **Clone the repo**

   ```bash
   git clone https://github.com/yourusername/beer-segmentation-mlops.git
   cd beer-segmentation-mlops
   ```
2. **Set up environment**

   ```bash
   conda env create -f environment.yml
   conda activate beer-segmentation
   ```
3. **Authenticate with GCP**

   ```bash
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   ```
4. **Configure environment variables**

   ```bash
   export MLFLOW_TRACKING_URI=<your-mlflow-uri>
   export GOOGLE_APPLICATION_CREDENTIALS=<path-to-service-account-key.json>
   ```

## Usage

1. **Run data ingestion**

   ```bash
   composer environments run <ENV_NAME> dags trigger -- dag_id=<your_dag>
   ```
2. **Explore data in notebooks**

   ```bash
   jupyter notebook notebooks/01_data_collection.ipynb
   ```
3. **Train models**

   ```bash
   python src/models/train.py
   ```
4. **Register model in MLflow**

   ```bash
   mlflow register-model --model-uri runs:/<run_id>/model --name beer-segmentation-model
   ```
5. **Deploy API**

   ```bash
   kubectl apply -f deployments/k8s
   ```
6. **Launch Streamlit app**

   ```bash
   streamlit run deployments/streamlit/app.py --server.port 8501
   ```

## Contributing

Please open issues or pull requests using the templates in `.github/`. Contributions to improve data pipelines, model performance, and MLOps workflows are welcome.

## License

[MIT License](LICENSE)
