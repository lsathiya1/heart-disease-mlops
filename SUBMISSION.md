# Heart Disease MLOps — Assignment Submission

**Student:** Slakshmi  
**Submission Date:** May 9, 2026  
**GitHub Repository:** https://github.com/SathiyaBITS/heart-disease-mlops

---

## Project Overview

End-to-end MLOps pipeline for heart disease prediction using the UCI dataset, featuring complete automation from data preprocessing through model deployment, with production-grade monitoring and observability.

---

## Deliverables Checklist

| # | Component | Status | Evidence |
|---|-----------|--------|----------|
| 1 | Data Preprocessing Pipeline | Complete | src/preprocess.py, EDA notebooks |
| 2 | Model Training with MLflow | Complete | src/train.py, mlflow_dashboard.png |
| 3 | FastAPI REST Service | Complete | src/api.py, 07_api_swagger.png |
| 4 | Dockerization | Complete | Dockerfile, image deployed |
| 5 | CI/CD Pipeline | Complete | .github/workflows/ |
| 6 | Kubernetes Deployment | Complete | k8s/, 01_kubectl_get_pods.png |
| 7 | Prometheus + Grafana Monitoring | Complete | k8s/servicemonitor.yaml, dashboards |
| 8 | Live Traffic Verification | Complete | 02_kubectl_logs.png, 08_predict_response.png |
| 9 | Documentation | Complete | README.md |

---

## Tech Stack

- **ML/Data:** Python, Pandas, Scikit-learn
- **Experiment Tracking:** MLflow
- **API Framework:** FastAPI + Pydantic + Uvicorn
- **Instrumentation:** prometheus-fastapi-instrumentator
- **Container:** Docker
- **CI/CD:** GitHub Actions
- **Orchestration:** Kubernetes v1.34.3 (Docker Desktop)
- **Monitoring:** Prometheus Operator + Grafana (kube-prometheus-stack)

---

## System Verification

### Cluster Health
- Kubernetes control plane: Healthy on https://127.0.0.1:51686
- Node: desktop-control-plane (Ready, 8h+ uptime)
- API replicas: 2/2 Running, zero restarts

### Monitoring Stack
- Prometheus: 2/2 API targets UP (10s scrape interval, ~5ms duration)
- Grafana dashboards: Live CPU, Memory, Network metrics
- ServiceMonitor: Auto-discovering API pods

### Performance Metrics (Live)
| Metric | Observed | Limit | Utilization |
|--------|----------|-------|-------------|
| CPU | 0.00280 cores | 0.500 cores | 1.4% |
| Memory | 125 MiB | 512 MiB | 24% |
| Network | ~1.4 kb/s | - | Minimal |
| Packet Drops | 0 | - | None |

### API Endpoints Verified
- POST /predict — 200 OK (live prediction tested)
- GET /health — Continuous health checks passing
- GET /metrics — Prometheus metrics exposed
- GET /docs — Interactive Swagger UI

---

## Evidence (screenshots/ folder)

1. **01_kubectl_get_pods.png** — Both API pods running stable
2. **02_kubectl_logs.png** — Live API traffic logs (200 OK responses)
3. **03_prometheus_targets.png** — Prometheus scraping targets UP
4. **04_grafana_cpu.png** — CPU usage dashboard
5. **05_grafana_memory.png** — Memory usage dashboard
6. **06_grafana_network.png** — Network I/O dashboard
7. **07_api_swagger.png** — FastAPI interactive documentation
8. **08_predict_response.png** — Live /predict endpoint response
9. **mlflow_dashboard.png** — MLflow experiment tracking
10. **eda/** — Exploratory data analysis plots
11. **training/** — Model training visualizations

---

## Project Structure

heart-disease-mlops/
- data/raw/heart_disease.csv (UCI dataset, 303 rows)
- src/api.py, train.py, preprocess.py
- models/ (trained joblib artifacts)
- mlruns/ (MLflow tracking data)
- k8s/deployment.yaml, service.yaml, servicemonitor.yaml, hpa.yaml
- tests/ (unit tests)
- notebooks/ (EDA)
- screenshots/ (11 evidence files)
- .github/workflows/ (CI/CD)
- Dockerfile
- requirements.txt
- README.md

---

## How to Run

Full instructions are in README.md. Quick reference:

1. **Local:** `uvicorn src.api:app --reload`
2. **Docker:** `docker build -t heart-disease-api . && docker run -p 8000:8000 heart-disease-api`
3. **Kubernetes:** `kubectl apply -f k8s/`
4. **Monitoring:** `helm install monitoring prometheus-community/kube-prometheus-stack -n monitoring --create-namespace`

---

## Key Achievements

- Complete MLOps lifecycle implemented end-to-end
- Production-grade Kubernetes deployment with 2 replicas
- Resource limits and requests properly configured
- Live monitoring with Prometheus + Grafana operational
- Continuous traffic served successfully (8h+ stable)
- Comprehensive documentation and evidence

---

## Future Enhancements (Roadmap)

- Persistent Volume Claims for stateful data
- Alertmanager integration with severity-based alerts
- Horizontal Pod Autoscaler (HPA already configured)
- Load testing with Locust
- API authentication (OAuth2/API Keys)
- Nginx Ingress Controller for production routing
- Model drift detection over time

---

**Repository Link:** https://github.com/SathiyaBITS/heart-disease-mlops  
**Submitted by:** Slakshmi  
**Date:** May 9, 2026
