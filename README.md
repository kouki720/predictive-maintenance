# Predictive Maintenance — Multimodal DataOps Pipeline

## 1. Project Overview

This project aims to develop an intelligent predictive maintenance system using industrial sensor data and technical maintenance reports.

The objective is to prepare and organize multimodal industrial data to support the development of Deep Learning models for machine condition classification.

The project combines:
- Industrial time-series data.
- Technical maintenance reports in PDF format.
- Text embeddings generated using Transformer models.
- Data validation, quality analysis and lineage tracking.
- Automated and reproducible data pipelines.

## 2. Project Architecture

The project follows a modular DataOps architecture.

### Main technologies

| Technology | Purpose |
|---|---|
| Python | Main development language |
| Pandas / NumPy | Data processing |
| DVC | Data and pipeline versioning |
| Prefect | Pipeline orchestration and monitoring |
| Pytest | Automated testing |
| PyYAML | Centralized configuration |
| Git / GitHub | Source-code versioning |
| Transformer models | Text embeddings |
| PyTorch | Deep Learning development |

## 3. Task 3 — Multimodal DataOps Pipeline

Task 3 focuses on data acquisition, preparation, validation and traceability.

The pipeline contains 20 DVC stages:

1. Download industrial sensor data.
2. Select relevant sensors.
3. Augment sensor data.
4. Validate data augmentation.
5. Analyze augmentation distributions.
6. Generate missing temporal periods.
7. Run data simulation.
8. Manage temporal data.
9. Create sensor metadata.
10. Validate the dataset.
11. Track data lineage.
12. Create the Bronze layer.
13. Load technical PDF reports.
14. Validate PDF reports.
15. Store validated reports.
16. Create report metadata.
17. Track report lineage.
18. Analyze sensor statistics.
19. Build sensor quality indicators.
20. Generate dataset statistics.

### Multimodal data preparation

The prepared data includes:

- Industrial sensor time series.
- Temporal sequences and missing-value masks.
- Technical PDF reports.
- Text embeddings generated using Transformer models.
- Dataset metadata and quality indicators.

The prepared multimodal data is intended for the Deep Learning phase.

## 4. Pipeline Architecture

```text
                 DATA SOURCES
                      |
          +-----------+-----------+
          |                       |
    Sensor Dataset          PDF Reports
          |                       |
          v                       v
    Data Processing        Text Processing
          |                       |
          v                       v
    Data Validation       Transformer Embeddings
          |                       |
          +-----------+-----------+
                      |
              Multimodal Dataset
                      |
               Data Quality
                      |
                DVC Pipeline
                      |
              Prefect Monitoring
```

## 5. Project Structure

```text
predictive-maintenance/
│
├── config/
│   └── params.yaml
│
├── datasets/
│   ├── raw/
│   ├── bronze/
│   ├── metadata/
│   ├── quality/
│   └── reports/
│
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── analytics/
│   ├── validation/
│   ├── common/
│   └── orchestration/
│       └── prefect_flow.py
│
├── tests/
│   └── unit/
│
├── logs/
│
├── .dvc/
├── .github/
│   └── workflows/
│
├── dvc.yaml
├── dvc.lock
├── Makefile
├── requirements.txt
└── README.md
```

## 6. Installation

### Clone the repository

```bash
git clone https://github.com/kouki720/predictive-maintenance.git
cd predictive-maintenance
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate it on Windows

```cmd
.venv\Scripts\activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 7. Pipeline Execution

The project provides multiple execution options through the Makefile.

| Command | Description |
|---|---|
| `make install` | Install project dependencies |
| `make test` | Run Pytest tests |
| `make pipeline` | Execute the pipeline through Prefect |
| `make prefect-flow` | Run the Prefect flow directly |
| `make dvc-pipeline` | Execute DVC directly |
| `make all` | Install dependencies, run tests and execute Prefect |

### Run DVC directly

```bash
dvc repro
```

### Run through Prefect

```bash
python -m src.orchestration.prefect_flow
```

### Start the Prefect dashboard server

```bash
prefect server start
```

The local Prefect dashboard is available at:

```text
http://127.0.0.1:4200
```

## 8. Data and Pipeline Versioning

DVC manages the data pipeline and its dependencies.

Git tracks source code, configuration and pipeline definitions.

The project uses:
- `dvc.yaml` for pipeline stages.
- `dvc.lock` for pipeline reproducibility.
- A configured DVC remote for data storage.
- Git tags to identify project milestones.

## 9. Testing and Continuous Integration

Pytest is used to validate project components.

GitHub Actions automates checks such as:

- Python syntax validation.
- YAML configuration validation.
- DVC pipeline structure validation.
- Pytest test collection and execution.

## 10. Current Development Status

### Completed

- Multimodal data preparation.
- Sensor data processing and validation.
- Technical PDF report acquisition and validation.
- Dataset statistics and quality analysis.
- DVC pipeline implementation.
- Prefect orchestration integration.
- Makefile execution commands.
- Initial automated testing and CI configuration.

### Next phase

**Task 4 — Multimodal Deep Learning**

The next development phase focuses on:

- PyTorch multimodal Dataset and DataLoader.
- Unimodal baseline models.
- Multimodal fusion architecture.
- Cross-Attention implementation.
- Model training and evaluation.
- MLflow experiment tracking.

---

**Project:** Predictive Maintenance  
**Repository:** https://github.com/kouki720/predictive-maintenance  
**Current milestone:** Task 3 — Multimodal DataOps Pipeline  
**Next milestone:** Task 4 — Multimodal Deep Learning
