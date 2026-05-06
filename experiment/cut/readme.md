# Segmentation Experiment

Experiment to evaluate the temporal segmentation algorithm (`segment_by_density_findpeaks()`) on the LLS_DDOS_1.0 dataset with ground truth phase labels.

## Dataset

### Source

DARPA 2000 Intrusion Detection Evaluation - LLS_DDOS_1.0 scenario. Multi-stage attack dataset with phase annotations.

### Structure

LLDOS 1.0 contains 5 attack phases. Phase transitions serve as ground truth boundaries for segmentation evaluation.

### Annotation Files

Located in `data/LLS_DDOS_1.0/data_and_labeling/`:
- `tcpdump_inside/mid-level-phase-{1..5}.xml`
- `tcpdump_dmz/mid-level-phase-{1..5}.xml`

## Data Format

Input CSV (e.g., `data/parsed_alerts.csv`):

Required columns:
- `ts`: Timestamp (parseable by pandas)

Optional columns:
- `group`: Group identifier (e.g., sensor/host/IP)
- `gt_label`: Ground truth label (phase or event name)
- `gt_boundary`: Ground truth boundary (0/1), marks phase transition points

## Algorithm

`segment_by_density_findpeaks()`:

1. Bin alerts by time window to compute density
2. Apply rolling smooth to density curve
3. Detect valleys (candidate cut points)
4. Filter valleys using quantile threshold
5. Fill long low-density gaps
6. Map cut points back to original indices
7. Merge short segments

## Parameters

- `BIN_SIZE`: Bin width ("auto" for adaptive)
- `SMOOTH_WINDOW`: Smoothing window size
- `VALLEY_PROMINENCE`: Valley prominence threshold
- `VALLEY_MAX_QUANTILE`: Valley height quantile threshold
- `MIN_SEGMENT_LEN`: Minimum segment length

## Evaluation Metrics

### Boundary Precision/Recall/F1

Match predicted boundaries to ground truth boundaries within tolerance window.

- TP: Correct boundary match
- FP: False boundary (no ground truth match)
- FN: Missed boundary

### Segment Purity

For each predicted segment, compute the majority class ratio of ground truth labels. Average weighted by segment length.

### Segment Count Error

Absolute difference between predicted and ground truth segment count.

## Usage

Run from project root:

```bash
python experiment/cut/run_experiment.py --input-csv data/parsed_alerts.csv
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input-csv` | Input CSV file path (required) | - |
| `--out-dir` | Output directory | outputs |

## Output

- `metrics.json` - Overall and per-group metrics
- `per_group_metrics.csv` - Metrics by group (inside/dmz)
- `segments.csv` - Predicted segment summary
- `data_with_pred_segments.csv` - Records with segment labels
- `group_*_density.png` - Density curve visualization