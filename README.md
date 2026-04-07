# Iris Dataset Analysis

A comprehensive data analysis of the Iris dataset using pandas, matplotlib, seaborn, and scikit-learn.

## Features

- Load and explore the Iris dataset
- Statistical analysis grouped by species (mean, standard deviation)
- Pairwise feature relationship visualization (pairplot)
- Correlation heatmap
- Export processed data to CSV

## Requirements

- Python 3.10+
- Docker & Docker Compose

## Quick Start

### Local Run (without Docker)

```bash
pip install -r requirements.txt
python iris_analysis.py
```

### Docker

```bash
docker build -t iris-analysis .
docker run --rm -v $(pwd)/output:/app/output iris-analysis
```

### Docker Compose

```bash
# Create output directory
mkdir -p output

# Build and run
docker compose up --build

# Or run in detached mode
docker compose up -d --build
```

## Output

After running, the following files are generated in the `output/` directory:

| File | Description |
|------|-------------|
| `iris_pairplot.png` | Pairwise scatter plot matrix colored by species |
| `iris_correlation_heatmap.png` | Feature correlation heatmap |
| `iris_processed.csv` | Processed dataset with species labels |

## Project Structure

```
iris-data-analysis/
├── iris_analysis.py          # Main analysis script
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker configuration
├── docker-compose.yml        # Docker Compose configuration
├── README.md                 # This file
├── output/                   # Generated output files
│   ├── iris_pairplot.png
│   ├── iris_correlation_heatmap.png
│   └── iris_processed.csv
└── .dockerignore             # Docker ignore file
```

## Dataset

The Iris dataset contains 150 samples across 3 species (setosa, versicolor, virginica) with 4 features each:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

## Commands

| Command | Description |
|---------|-------------|
| `python iris_analysis.py` | Run locally |
| `docker build -t iris-analysis .` | Build Docker image |
| `docker run --rm iris-analysis` | Run container |
| `docker compose up` | Build and run with Docker Compose |
| `docker compose up -d` | Run in detached mode |
| `docker compose down` | Stop containers |