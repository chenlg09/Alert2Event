# Alert2Event

Unsupervised security alert sequence clustering and event extraction framework.

## Overview

This project implements an unsupervised pipeline for extracting security events from alert sequences. The pipeline consists of three stages:

1. **Temporal Segmentation** - Divide alert sequences into segments based on density valleys
2. **Sequence Embedding** - Encode segments using LSTM self-supervised encoder (lstm_selfsup)
3. **Unsupervised Clustering** - Cluster segments using DBSCAN or HDBSCAN

## Project Structure

```
Alert2Event/
├── src/                          # Core implementation
│   ├── preprocessing/            # Data loading and grouping
│   ├── sequence_cut/            # Temporal segmentation (density valley detection)
│   ├── alerts_embedding/         # Segment embedding (SBERT / LSTM)
│   ├── sequence_cluster/         # Clustering (DBSCAN / HDBSCAN)
│   └── LLM_judgment/           # LLM-based event classification (optional)
│
├── baseline/                     # Baseline methods
│   ├── ngram/                   # N-gram baseline
│   ├── freq_pattern/            # Frequent pattern baseline
│   ├── fixed_windows/          # Fixed window baseline
│   └── deepcase/               # DeepCASE implementation
│
├── experiment/                   # Experiment scripts
├── data/                       # Input data
├── outputs/                    # Output results
├── tools/                      # Utility scripts
│
├── __main__.py                 # Main pipeline entry
└── requirements.txt            # Dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

- **Python**: 3.10.0
- Required packages: numpy, pandas, scikit-learn, scipy, tqdm
- Optional packages: torch, sentence-transformers, transformers, hdbscan

## Usage

### CLI

Run the full pipeline:

```bash
python __main__.py \
    --input data/parsed_alerts_dmz.csv \
    --time_col ts \
    --group_cols source_ip \
    --output_dir ./outputs/run_001 \
    --embed_mode lstm_selfsup \
    --cluster_algo dbscan \
    --dbscan_eps 0.3 \
    --embed_device cuda:1 \
    --no-plots
```

Quick test with sample data:

```bash
python __main__.py \
    --input data/sample_alerts.csv \
    --time_col first_access_time \
    --group_cols alarm_sip \
    --output_dir ./outputs/sample_run \
    --embed_mode lstm_selfsup \
    --embed_device cuda:1 \
    --no-plots
```

Key parameters:
- `--input`: Input CSV file path
- `--time_col`: Timestamp column name
- `--group_cols`: Grouping column(s), typically "source_ip" or "alarm_sip"
- `--embed_mode`: Embedding mode - only "lstm_selfsup" (LSTM self-supervised)
- `--cluster_algo`: Clustering algorithm - "dbscan" or "hdbscan"
- `--dbscan_eps`: DBSCAN radius parameter
- `--embed_device`: Embedding device (e.g., "cuda:1")
- `--lstm_device`: LSTM device (e.g., "cuda:1")
- `--no-plots`: Disable plotting outputs

### Python API

```python
from src.preprocessing.preprocessing import preprocess_alerts
from src.sequence_cut.sequence_cut import segment_by_density_findpeaks
from src.alerts_embedding.segment_text_embedder import SegmentTextEmbedder, SegmentTextEmbedderConfig
from src.sequence_cluster.segment_cluster import SegmentClusterer, SegmentClustererConfig

# 1. Preprocess: load and group alerts
groups, meta = preprocess_alerts(
    file_path="data/alert.csv",
    time_col="first_access_time",
    group_cols=["alarm_sip"],
)

# 2. Segment: density valley detection
segments_2d = []
for g in groups:
    segs, _ = segment_by_density_findpeaks(g["alert_list"], g["time_list"])
    segments_2d.extend(segs)

# 3. Embed: SBERT encoding
config = SegmentTextEmbedderConfig(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    device="cuda"
)
embedder = SegmentTextEmbedder(config)
embeddings = embedder.encode_segments(segments_2d)

# 4. Cluster: DBSCAN
config = SegmentClustererConfig(cluster_algo="dbscan", dbscan_eps=0.3)
clusterer = SegmentClusterer(config)
labels = clusterer.fit_predict(embeddings)
```

## Data Format

Input CSV should contain:
- Timestamp column (e.g., `ts` or `first_access_time`)
- Grouping column (e.g., `source_ip` or `alarm_sip`)
- Alert content columns (e.g., `signature_name`, `service_name`)

Optional:
- `label` column for evaluation (1 = real attack, 0 = false positive)

Example:
```csv
ts,group,source_ip,target_ip,service_name,label
2024-01-15 10:00:00,dmz,192.168.1.100,10.0.0.1,SQL Injection,1
2024-01-15 10:00:05,dmz,192.168.1.100,10.0.0.1,SQL Injection,1
```

## Example

See `data/sample_alerts.csv` for test data (521 records with label column for evaluation):

```bash
python __main__.py \
    --input data/sample_alerts.csv \
    --time_col first_access_time \
    --group_cols alarm_sip \
    --output_dir ./outputs/sample_run \
    --embed_mode lstm_selfsup \
    --embed_device cuda:1 \
    --no-plots
```

## Output

- `alerts_with_clusters.csv` - Alerts with cluster labels
- `segment_summary.csv` - Segment statistics
- Embeddings and cluster labels (if enabled)