#!/bin/bash
# Example: Run Alert2Event via CLI
# =================================
# This demonstrates how to run the pipeline using the command-line interface.

# Navigate to project root
cd "$(dirname "$0")/.."

# Example 1: Run with LSTM self-supervised embedding (using parsed_alerts_dmz.csv)
python __main__.py \
    --input data/parsed_alerts_dmz.csv \
    --time_col ts \
    --group_cols source_ip \
    --output_dir outputs/example_cli_run \
    --embed_mode lstm_selfsup \
    --cluster_algo dbscan \
    --dbscan_eps 0.3 \
    --embed_device cuda:1 \
    --no-plots

# Example 2: Run with LSTM self-supervised embedding
# python __main__.py \
#     --input data/parsed_alerts_dmz.csv \
#     --time_col ts \
#     --group_cols source_ip \
#     --output_dir outputs/example_lstm_run \
#     --embed_mode lstm_selfsup \
#     --cluster_algo hdbscan \
#     --hdbscan_min_cluster_size 5 \
#     --no-plots

# Example 3: With plots enabled
# python __main__.py \
#     --input data/parsed_alerts_dmz.csv \
#     --time_col ts \
#     --group_cols source_ip \
#     --output_dir outputs/example_with_plots \
#     --save_plots

# Example 4: With LLM judgment (requires API key)
# python __main__.py \
#     --input data/parsed_alerts_dmz.csv \
#     --time_col ts \
#     --group_cols source_ip \
#     --output_dir outputs/example_llm \
#     --enable_llm