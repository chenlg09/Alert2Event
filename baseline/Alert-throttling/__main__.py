import math
import numpy as np
import pandas as pd
from collections import defaultdict

# Read dataset with time parsing
df = pd.read_csv('../../data/alert_cn_with_label.csv', parse_dates=['first_access_time'], encoding='gbk')

# Set time window (in seconds; e.g., 60*60 = 1 hour)
time_window = 60 * 60

# Step 1: Group alerts into clusters by SignatureID within the time window
clusters = defaultdict(list)
last_seen = defaultdict(list)

for _, row in df.iterrows():
    signature_id = row['type']
    timestamp = row['first_access_time']

    if signature_id not in last_seen:
        # Create new cluster for first occurrence of this SignatureID
        last_seen[signature_id].append((timestamp, [row]))
    else:
        added_to_cluster = False
        # Try to add to an existing cluster in the time window
        for i, (last_ts, cluster_rows) in enumerate(last_seen[signature_id]):
            time_diff = (timestamp - last_ts).total_seconds()
            if time_diff <= time_window:
                last_seen[signature_id][i] = (last_ts, cluster_rows + [row])
                added_to_cluster = True
                break
        if not added_to_cluster:
            # Create new cluster if outside time window
            last_seen[signature_id].append((timestamp, [row]))

# Step 2: Aggregate each cluster, preserving all fields dynamically
clustered_data = []
for signature_id, clusters_list in last_seen.items():
    for cluster in clusters_list:
        timestamp, cluster_rows = cluster
        columns = cluster_rows[0].keys()
        cluster_info = {f'{signature_id}': signature_id}

        for col in columns:
            if col != f'{signature_id}':
                # Deduplicate values in the field
                cluster_info[col] = list(set([row[col] for row in cluster_rows]))
            else:
                cluster_info[col] = signature_id

        clustered_data.append(cluster_info)

clustered_df = pd.DataFrame(clustered_data)

# Step 3: Evaluate clustering performance metrics

# 1. Total number of alerts
N = len(df)

# 2. Number of clusters
P = len(clustered_df)

# 3. Number of unclustered (noise) alerts (0 in this method)
R = 0

# 4. Coverage rate
coverage = (N - R) / N

# 5. Homogeneity: average fraction of pure clusters (single label)
unique_labels = clustered_df['output'].values
homogeneity = np.mean([len(np.unique(labels)) == 1 for labels in unique_labels])

# 6. Average number of alerts per cluster
avg_cluster_size = N / P

# 7. Sampling size per cluster (dynamic based on homogeneity)
Q_base = 10
Q = math.ceil(Q_base * (1 / homogeneity)) if homogeneity > 0 else Q_base

# 8. Total number of alerts to review
reviewed_alerts = P * Q + R

# 9. Workload reduction rate
WR = 1 - (reviewed_alerts / N)

# 10. Efficient cluster rate (percentage of pure clusters)
efficient_clusters = len(clustered_df[clustered_df['output'].apply(lambda x: len(set(x)) == 1)])
efficient_cluster_rate = efficient_clusters / P

# Print all metrics
print(f"Alerts (N): {N}")
print(f"Clusters (P): {P}")
print(f"Noise/Unclustered (R): {R}")
print(f"Coverage: {coverage}")
print(f"Homogeneity (HS): {homogeneity}")
print(f"Avg. Cluster Size: {avg_cluster_size}")
print(f"Sampling size (Q) @ θ: {Q}")
print(f"Reviewed Alerts: {reviewed_alerts}")
print(f"Workload Reduction (WR): {WR}")
print(f"Efficient-cluster rate: {efficient_cluster_rate}")

# Step 4: Save clustered result
output_filename = f"alert-throttling-{time_window // 60}min.csv"
clustered_df.to_csv(output_filename, index=False)
print(f"Alert throttling result saved to {output_filename}")