# Data Directory

This directory contains input data files for Alert2Event pipeline.

## Files

### parsed_alerts.csv / parsed_alerts_dmz.csv / parsed_alerts_inside.csv

Real security alert data parsed from **LLSDDOS 1.0** dataset (DARPA 2000 Intrusion Detection Evaluation).

- Source: `data/LLS_DDOS_1.0/`
- Contains ground truth labels for evaluation

### sample_alerts.csv

Synthetic sample data for testing the pipeline workflow.

- **NOT real attack data** - generated for testing only
- Contains `label` column: `1` = real attack, `0` = false positive
- Use to verify the pipeline runs correctly before using real data

## Usage

```bash
# Use real data
python __main__.py --input data/parsed_alerts_dmz.csv --time_col ts --group_cols source_ip --embed_device cuda:1 --no-plots

# Use sample data
python __main__.py --input data/sample_alerts.csv --time_col first_access_time --group_cols alarm_sip --embed_device cuda:1 --no-plots
```