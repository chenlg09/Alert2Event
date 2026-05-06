# Alert2Event Examples

This directory contains example code for running the Alert2Event pipeline.

## Directory Structure

```
example/
├── run_pipeline.py      # Python API example
├── run_cli.sh          # CLI example script
└── README.md           # This file
```

Sample data is in `data/sample_alerts.csv`.

## Data Format

`data/sample_alerts.csv` contains the following columns:

| Column | Description |
|--------|-------------|
| alarm_sip | Source IP of the alert |
| first_access_time | Timestamp |
| alarm_dip | Destination IP |
| alarm_dport | Destination port |
| attack_type | Attack type |
| signature_name | Alert signature |
| label | 1 = real attack, 0 = false positive |

## Usage

### Method 1: Python API

```bash
python example/run_pipeline.py
```

### Method 2: CLI

```bash
bash example/run_cli.sh
```

Or run directly with Python:

```bash
python __main__.py \
    --input data/parsed_alerts_dmz.csv \
    --time_col ts \
    --group_cols source_ip \
    --output_dir outputs/my_run \
    --embed_mode sbert_segment \
    --cluster_algo dbscan \
    --no-plots
```

## Parameter Reference

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input` | Input CSV file path | Required |
| `--time_col` | Time column name | ts |
| `--group_cols` | Grouping columns (comma-separated) | source_ip |
| `--output_dir` | Output directory | outputs/manual_run |
| `--embed_mode` | Embedding mode: only lstm_selfsup (LSTM self-supervised) | lstm_selfsup |
| `--cluster_algo` | Clustering algorithm: dbscan / hdbscan | dbscan |
| `--dbscan_eps` | DBSCAN radius | 0.3 |
| `--embed_device` | Embedding device (e.g., cuda:1) | cuda:0 |
| `--lstm_device` | LSTM device (e.g., cuda:1) | cuda:0 |
| `--save_plots` | Save segmentation plots | False |
| `--enable_llm` | Enable LLM judgment | False |
