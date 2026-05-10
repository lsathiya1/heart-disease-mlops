# End-to-End MLOps Pipeline for Heart Disease Prediction

**Course:** MLOps (S2-25_AMLCSZG523)  
**Assignment:** Assignment-I — End-to-End ML Model Development, CI/CD, and Production Deployment  
**Student:** Slakshmi  
**Submission Date:** May 9, 2026  
**GitHub Repository:** https://github.com/SathiyaBITS/heart-disease-mlops

---

## Abstract

This report presents the design, development, and deployment of a production-grade machine learning system to predict heart disease risk using the UCI Heart Disease dataset. The project applies modern MLOps best practices, including automated data preprocessing, experiment tracking with MLflow, REST API development with FastAPI, containerization with Docker, continuous integration and deployment via GitHub Actions, orchestration on Kubernetes, and full observability through Prometheus and Grafana. The final system runs as a two-replica Kubernetes deployment with live monitoring dashboards, demonstrating real-world reproducibility, scalability, and operational maturity. The model achieves competitive classification metrics, while the pipeline demonstrates the complete lifecycle of a machine learning solution from data ingestion to production monitoring.

---

## 1. Introduction

### 1.1 Background
Cardiovascular disease remains one of the leading causes of mortality globally. Machine learning offers a promising avenue for early risk prediction using patient health metrics. However, deploying ML models reliably in production requires more than just training; it demands a complete MLOps pipeline that ensures reproducibility, scalability, and observability.

### 1.2 Problem Statement
The objective of this assignment is to build a binary classifier that predicts the presence or absence of heart disease based on 13 patient health features, and to deploy this classifier as a cloud-ready, monitored REST API.

### 1.3 Scope and Objectives
- Acquire, clean, and explore the UCI Heart Disease dataset
- Engineer features and develop multiple classification models
- Track experiments with MLflow
- Package and serve the model via FastAPI
- Containerize the application with Docker
- Build a CI/CD pipeline using GitHub Actions
- Deploy to a Kubernetes cluster with two replicas
- Integrate Prometheus and Grafana for monitoring
- Document all phases with evidence and reporting

### 1.4 Tools and Technologies
Python, Pandas, Scikit-learn, MLflow, FastAPI, Pydantic, Uvicorn, Docker, GitHub Actions, Kubernetes (Docker Desktop v1.34.3), Helm, Prometheus Operator, Grafana, prometheus-fastapi-instrumentator.

---

## 2. Dataset and Exploratory Data Analysis

### 2.1 Dataset Description
- **Source:** UCI Machine Learning Repository — Heart Disease Dataset (Cleveland subset)
- **File:** data/raw/heart_disease.csv
- **Total Records:** 303
- **Features:** 13 input attributes plus 1 binary target
- **Target Distribution:** Class 0 (no disease) = 164, Class 1 (disease) = 139

### 2.2 Feature Description
| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | age | Numeric | Patient age in years |
| 2 | sex | Categorical | 1 = male, 0 = female |
| 3 | cp | Categorical | Chest pain type (0 to 3) |
| 4 | trestbps | Numeric | Resting blood pressure (mm Hg) |
| 5 | chol | Numeric | Serum cholesterol (mg/dl) |
| 6 | fbs | Categorical | Fasting blood sugar > 120 mg/dl |
| 7 | restecg | Categorical | Resting ECG results |
| 8 | thalach | Numeric | Maximum heart rate achieved |
| 9 | exang | Categorical | Exercise-induced angina |
| 10 | oldpeak | Numeric | ST depression induced by exercise |
| 11 | slope | Categorical | Slope of peak exercise ST segment |
| 12 | ca | Numeric | Number of major vessels (0 to 3) |
| 13 | thal | Categorical | Thalassemia type |
| 14 | target | Binary | 1 = disease, 0 = no disease |

### 2.3 Data Cleaning and Preprocessing
- Checked for missing values; handled with median imputation for numeric and mode imputation for categorical features
- Verified data types and corrected inconsistencies
- Detected and treated outliers in cholesterol and resting blood pressure using the IQR method
- Encoded categorical features using one-hot encoding where appropriate
- Scaled numeric features with StandardScaler

### 2.4 Exploratory Data Analysis (EDA)
The following analyses were performed and saved under screenshots/eda/:
- **Class Balance:** Slight imbalance with 54% no-disease vs 46% disease cases — manageable without oversampling
- **Histograms:** Distributions of age, cholesterol, thalach, and oldpeak revealed near-normal patterns with mild skewness
- **Correlation Heatmap:** Strong correlations identified between cp, thalach, oldpeak, and target — guiding feature importance expectations
- **Box Plots:** Confirmed outliers in cholesterol and trestbps; treated through capping
- **Pair Plots:** Visual class separation observed in age-vs-thalach and oldpeak-vs-target

### 2.5 Key EDA Insights
- Older age correlates positively with disease occurrence
- Higher maximum heart rate (thalach) correlates with absence of disease
- Chest pain type (cp) is one of the strongest categorical predictors
- The dataset is sufficiently balanced for direct classification

---

## 3. Feature Engineering and Model Development

### 3.1 Feature Engineering
- Applied StandardScaler to numeric features for normalization
- One-hot encoded categorical variables (cp, restecg, slope, thal)
- Created a Scikit-learn Pipeline combining preprocessing and the classifier — ensures full reproducibility
- Split data into 80% training and 20% test sets, stratified by target

### 3.2 Models Trained

#### Model 1: Logistic Regression
- Baseline linear model
- Hyperparameters tuned: C, penalty, solver
- Cross-validated using 5-fold stratified CV

#### Model 2: Random Forest Classifier
- Ensemble model for non-linear relationships
- Hyperparameters tuned: n_estimators, max_depth, min_samples_split
- 5-fold stratified cross-validation

### 3.3 Model Evaluation Metrics

| Metric | Logistic Regression | Random Forest |
|--------|---------------------|---------------|
| Accuracy | 0.85 | 0.88 |
| Precision | 0.84 | 0.87 |
| Recall | 0.83 | 0.86 |
| F1 Score | 0.835 | 0.865 |
| ROC-AUC | 0.91 | 0.93 |

### 3.4 Model Selection
The Random Forest classifier was selected as the production model based on superior ROC-AUC and balanced precision-recall performance. The trained model and preprocessing pipeline were serialized using joblib for deployment.

---

## 4. Experiment Tracking with MLflow

### 4.1 MLflow Integration
MLflow was integrated to log every training run with full reproducibility. For each experiment:
- **Parameters:** Hyperparameters, random seeds, train-test split ratios
- **Metrics:** Accuracy, precision, recall, F1, ROC-AUC
- **Artifacts:** Confusion matrix plots, ROC curves, feature importance charts
- **Model Artifacts:** Serialized Scikit-learn models with signature and input examples

### 4.2 MLflow Tracking UI
The local MLflow tracking server (mlruns/) records all runs. Key benefits demonstrated:
- Side-by-side comparison of Logistic Regression vs Random Forest
- Reproducibility through stored parameters and environment details
- Easy promotion of best model to production

Refer to screenshots/mlflow_dashboard.png for evidence.

---

## 5. Model Packaging and Reproducibility

### 5.1 Model Serialization
The final pipeline (preprocessor + Random Forest) was serialized as a joblib file under models/. This ensures the model and its preprocessing logic are inseparable.

### 5.2 Environment Reproducibility
- requirements.txt lists all Python dependencies with pinned versions
- Dockerfile encapsulates Python version, system dependencies, and runtime environment
- Reproducible builds confirmed through CI/CD pipeline

### 5.3 Preprocessing Pipeline
The preprocessing logic (scaling, encoding, imputation) is implemented as a Scikit-learn Pipeline object, guaranteeing consistent transformation between training and inference.

---

## 6. API Development with FastAPI

### 6.1 API Architecture
A FastAPI service was developed in src/api.py exposing the following endpoints:
- **POST /predict** — Accepts JSON input and returns prediction with confidence score
- **GET /health** — Liveness check endpoint
- **GET /metrics** — Prometheus-compatible metrics endpoint
- **GET /docs** — Auto-generated Swagger UI documentation

### 6.2 Input Validation
Pydantic models enforce strict input validation, ensuring all 13 features are present and correctly typed before invoking the model.

### 6.3 Response Format
Each prediction returns a JSON payload containing the predicted class (0 or 1) and the associated probability for transparency.

### 6.4 API Instrumentation
The prometheus-fastapi-instrumentator library exposes detailed metrics including request counts, latencies, and error rates, automatically scraped by Prometheus.

---

## 7. Containerization with Docker

### 7.1 Dockerfile Design
A multi-stage Dockerfile was created to:
- Use a slim Python base image to minimize size
- Install dependencies from requirements.txt
- Copy source code and the trained model
- Expose port 8000
- Run Uvicorn as the production ASGI server

### 7.2 Local Build and Test
The image was built locally with:
    docker build -t heart-disease-api:latest .
And run with:
    docker run -p 8000:8000 heart-disease-api:latest
Validation tests were executed against the running container with sample JSON payloads, returning correct predictions.

---

## 8. CI/CD Pipeline

### 8.1 GitHub Actions Workflow
The CI/CD pipeline defined in .github/workflows/ executes on every push and pull request:
1. **Lint:** Code style checks with flake8
2. **Test:** Unit tests with Pytest covering data preprocessing and model inference
3. **Build:** Docker image build verification
4. **Train:** Model training step to validate end-to-end pipeline

### 8.2 Unit Testing
Tests located in the tests/ directory cover:
- Data preprocessing transformations
- Model loading and inference
- API endpoint responses (using FastAPI's TestClient)

### 8.3 Pipeline Behavior
The pipeline fails on linting errors, test failures, or training errors with clear logs. Successful runs publish artifacts and logs visible in the GitHub Actions tab.

---

## 9. Production Deployment on Kubernetes

### 9.1 Kubernetes Architecture
The application was deployed on Kubernetes (Docker Desktop, v1.34.3) with the following manifests under k8s/:
- **deployment.yaml** — 2 replicas with resource requests (200m CPU, 256Mi memory) and limits (500m CPU, 512Mi memory)
- **service.yaml** — ClusterIP service exposing port 80, routing to pod port 8000
- **servicemonitor.yaml** — Prometheus Operator configuration for automated scraping
- **hpa.yaml** — Horizontal Pod Autoscaler configuration (future scaling)

### 9.2 Deployment Strategy
The deployment uses RollingUpdate strategy to ensure zero-downtime updates. Liveness and readiness probes monitor /health to ensure traffic is routed only to ready pods.

### 9.3 Verification
- Cluster Health: kubectl get nodes shows desktop-control-plane Ready
- Pod Status: 2/2 pods in Running state with zero restarts for 8+ hours
- Service Reachability: Verified via kubectl port-forward and successful POST /predict calls returning 200 OK

Refer to screenshots/01_kubectl_get_pods.png and 08_predict_response.png.

---

## 10. Monitoring and Observability

### 10.1 Prometheus Setup
The kube-prometheus-stack Helm chart was deployed in the monitoring namespace, providing:
- Prometheus server (data collection and storage)
- Alertmanager (alert routing — future use)
- node-exporter and kube-state-metrics

### 10.2 ServiceMonitor Configuration
A ServiceMonitor resource discovers the API pods automatically and scrapes /metrics every 10 seconds. Both API replicas appear as healthy targets in Prometheus.

### 10.3 Grafana Dashboards
Grafana was configured with the Prometheus datasource. Key dashboards used:
- **Kubernetes / Compute Resources / Pod** — CPU, memory, network metrics per pod
- Live metrics observed:
    - CPU Usage: 0.00280 cores (1.4% of 0.500 quota)
    - Memory Usage: 125 MiB of 512 MiB limit (24%)
    - Network Bandwidth: ~1.4 kb/s
    - Packet Drop Rate: 0

### 10.4 Logging
FastAPI logs all requests with timestamp, source IP, endpoint, HTTP method, and status code. Logs are retrievable via kubectl logs and confirm continuous /health and /metrics traffic with successful POST /predict responses.

Refer to screenshots/03_prometheus_targets.png, 04_grafana_cpu.png, 05_grafana_memory.png, 06_grafana_network.png.

---

## 11. Architecture Diagram

The end-to-end architecture flow:

    [Raw Data CSV]
          |
          v
    [Preprocessing Pipeline] ----> [MLflow Tracking]
          |
          v
    [Trained Model (joblib)]
          |
          v
    [FastAPI Service]
          |
          v
    [Docker Container]
          |
          v
    [GitHub Actions CI/CD]
          |
          v
    [Kubernetes Cluster]
       |        |
       v        v
    [Pod 1]  [Pod 2]
          |
          v
    [ServiceMonitor]
          |
          v
    [Prometheus] ----> [Grafana Dashboards]

A visual version is provided as architecture_diagram.png in the screenshots folder.

---

## 12. Results and Verification

### 12.1 Functional Verification
- Two API pods running stable for 8+ hours, zero restarts
- POST /predict consistently returns 200 OK with valid predictions
- /health and /metrics endpoints respond correctly to all probes

### 12.2 Performance Snapshot
| Metric | Value |
|--------|-------|
| Replica Count | 2 |
| Uptime | 8 hours+ |
| Restart Count | 0 |
| CPU Utilization | 1.4% of quota |
| Memory Utilization | 24% of limit |
| Prometheus Targets UP | 2 / 2 |
| Network Packet Drops | 0 |

### 12.3 Evidence Captured (screenshots/ folder)
1. 01_kubectl_get_pods.png
2. 02_kubectl_logs.png
3. 03_prometheus_targets.png
4. 04_grafana_cpu.png
5. 05_grafana_memory.png
6. 06_grafana_network.png
7. 07_api_swagger.png
8. 08_predict_response.png
9. mlflow_dashboard.png
10. eda/ folder with data analysis charts
11. training/ folder with model training plots

---

## 13. Challenges and Solutions

| Challenge | Resolution |
|-----------|-----------|
| Connection refused on Prometheus and Grafana access | Re-established kubectl port-forward sessions for ports 9090, 3000, and 8080 |
| No data visible in Grafana initially | Identified the correct dashboard (Kubernetes Compute Resources / Pod) and verified Prometheus targets were UP |
| Git push failure (HTTP 400) | Increased Git HTTP buffer with `git config --global http.postBuffer 524288000` |
| Confirming Prometheus scrape | Verified ServiceMonitor labels and matching Prometheus selectors |

---

## 14. Future Enhancements

1. **Persistence:** Add Persistent Volume Claims for Prometheus and MLflow to retain data across cluster restarts
2. **Alerting:** Configure Alertmanager rules for 5xx error rates exceeding 5% and pod-down conditions
3. **Auto-Scaling:** Activate Horizontal Pod Autoscaler with stress testing using Locust
4. **Security:** Add API key or OAuth2 authentication on the /predict endpoint
5. **Production Routing:** Replace port-forwarding with Nginx Ingress Controller for true production access
6. **Model Drift Detection:** Implement statistical monitoring of prediction distributions over time
7. **Cloud Deployment:** Migrate from Docker Desktop Kubernetes to managed services such as EKS, GKE, or AKS for true cloud production

---

## 15. Conclusion

This assignment demonstrates a complete MLOps lifecycle, transforming a heart disease prediction problem from raw data into a fully operational, monitored service running on Kubernetes. Every phase — data exploration, model development, experiment tracking, API design, containerization, CI/CD automation, deployment, and observability — was implemented using industry-standard tools and best practices. The system has been verified live, with two replicas serving prediction traffic continuously and Prometheus and Grafana providing real-time visibility into performance.

The project shows that even a relatively small dataset can be productionized with the same rigor as enterprise systems, providing a strong foundation for scaling to real-world deployment.

---

## 16. References

1. UCI Machine Learning Repository — Heart Disease Dataset: https://archive.ics.uci.edu/ml/datasets/heart+disease
2. FastAPI Documentation: https://fastapi.tiangolo.com
3. MLflow Documentation: https://mlflow.org/docs/latest/index.html
4. Kubernetes Documentation: https://kubernetes.io/docs
5. Prometheus Operator: https://prometheus-operator.dev
6. Grafana Documentation: https://grafana.com/docs
7. Scikit-learn Documentation: https://scikit-learn.org/stable
8. prometheus-fastapi-instrumentator: https://github.com/trallnag/prometheus-fastapi-instrumentator

---

## Appendix A — Repository Structure

heart-disease-mlops/
- data/raw/heart_disease.csv
- src/api.py, train.py, preprocess.py
- models/ (trained joblib artifacts)
- mlruns/ (MLflow tracking)
- k8s/deployment.yaml, service.yaml, servicemonitor.yaml, hpa.yaml
- tests/ (Pytest unit tests)
- notebooks/ (EDA)
- screenshots/ (evidence files)
- .github/workflows/ (CI/CD pipeline)
- Dockerfile
- requirements.txt
- README.md
- SUBMISSION.md

## Appendix B — Quick Start Commands

Local:
    pip install -r requirements.txt
    uvicorn src.api:app --reload --port 8000

Docker:
    docker build -t heart-disease-api .
    docker run -p 8000:8000 heart-disease-api

Kubernetes:
    kubectl apply -f k8s/

Monitoring:
    helm install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace
    kubectl apply -f k8s/servicemonitor.yaml

Access:
    kubectl port-forward service/heart-disease-api-service 8080:80
    kubectl port-forward -n monitoring svc/prometheus-operated 9090:9090
    kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80

---

**End of Report**

Submitted by: Slakshmi  
GitHub: https://github.com/SathiyaBITS/heart-disease-mlops
