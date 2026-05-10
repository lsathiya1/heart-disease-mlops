# Heart Disease Prediction — End-to-End MLOps Pipeline

## Overview
A production-grade MLOps system that predicts heart disease using the UCI Heart Disease dataset. The project covers the complete ML lifecycle: data processing, model training with experiment tracking, REST API deployment, containerization, CI/CD automation, Kubernetes orchestration, and full observability with Prometheus + Grafana.

## Architecture

Data (CSV) -> Preprocessing -> Model Training (Scikit-learn + MLflow)
   -> FastAPI Service (/predict, /health, /metrics)
   -> Docker Container -> GitHub Actions (CI/CD)
   -> Kubernetes Deployment (2 replicas + Service)
   -> Prometheus (ServiceMonitor) -> Grafana Dashboards

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML / Data | Python, Pandas, Scikit-learn |
| Experiment Tracking | MLflow |
| API | FastAPI, Pydantic, Uvicorn |
| Instrumentation | prometheus-fastapi-instrumentator |
| Container | Docker |
| CI/CD | GitHub Actions |
| Orchestration | Kubernetes (Docker Desktop, v1.34.3) |
| Monitoring | Prometheus Operator, Grafana |

## Project Structure

heart-disease-mlops/
- data/raw/heart_disease.csv (UCI dataset)
- src/api.py, train.py, preprocess.py
- models/ (trained artifacts)
- mlruns/ (MLflow tracking)
- k8s/deployment.yaml, service.yaml, servicemonitor.yaml
- tests/, notebooks/, screenshots/
- Dockerfile, requirements.txt, README.md

## Quick Start

### 1. Local Development
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    python src/train.py
    uvicorn src.api:app --reload --port 8000

### 2. Docker
    docker build -t heart-disease-api:latest .
    docker run -p 8000:8000 heart-disease-api:latest

### 3. Kubernetes Deployment
    kubectl apply -f k8s/
    kubectl get pods

### 4. Monitoring Stack
    helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
    helm install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace
    kubectl apply -f k8s/servicemonitor.yaml

### 5. Access Services
    kubectl port-forward service/heart-disease-api-service 8080:80
    kubectl port-forward -n monitoring svc/prometheus-operated 9090:9090
    kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80

| Service | URL | Credentials |
|---------|-----|-------------|
| API Docs | http://localhost:8080/docs | - |
| Prometheus | http://localhost:9090 | - |
| Grafana | http://localhost:3000 | admin / prom-operator |

## Test the API

    curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'

## Verification and Results

### Cluster Health
- Kubernetes v1.34.3 on Docker Desktop
- 2 API pod replicas running stable for 8+ hours, zero restarts
- Control plane healthy

### Monitoring
- Prometheus: 2/2 API targets UP (10s scrape interval)
- Grafana: Live CPU, Memory, Network dashboards
- ServiceMonitor auto-discovering API endpoints

### Resource Efficiency

| Metric | Value | Limit |
|--------|-------|-------|
| CPU Usage | 0.00280 cores | 0.500 (1.4% quota) |
| Memory Usage | 125 MiB | 512 MiB (24%) |
| Network Bandwidth | ~1.4 kb/s | - |
| Packet Drop Rate | 0 | - |

### API Performance
- POST /predict - 200 OK verified in pod logs
- /health - Continuous health checks passing
- /metrics - Prometheus instrumentation exposed

## Evidence (screenshots/)
- 01_kubectl_get_pods.png - Pods running
- 02_kubectl_logs.png - Live API traffic
- 03_prometheus_targets.png - Scraping targets UP
- 04_grafana_cpu.png - CPU dashboard
- 05_grafana_memory.png - Memory dashboard
- 06_grafana_network.png - Network I/O dashboard
- 07_api_swagger.png - Interactive API docs
- 08_predict_response.png - Live prediction response
- mlflow_dashboard.png - Experiment tracking
- eda/ - Exploratory data analysis
- training/ - Model training results

## Future Enhancements
- Persistent Volume Claims for Prometheus and MLflow
- Alertmanager rules (5xx error rate > 5%)
- Horizontal Pod Autoscaler + Locust load testing
- API key / OAuth2 authentication
- Nginx Ingress Controller for production routing
- Model drift detection over time

## Author
Slakshmi - May 2026
