import pandas as pd
import json
from typing import Dict, List
import requests
from requests.adapters import HTTPAdapter
import time

# ====================== Config ======================
EVENT_ID_FIELD = "segment_index"

# LLM Configuration
# Set these to your actual API endpoint and model when running with real API
API_URL = "http://api/v1/chat/completions"  # Replace with your API URL, e.g., "https://api.anthropic.com/v1/messages"
MODEL_NAME = "/Opus4.1"  # Replace with your model name, e.g., "claude-opus-4-7"
MAX_RETRIES = 2
TIMEOUT = 600

# ====================== Utilities ======================
def load_alert_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, encoding="utf-8")
    if EVENT_ID_FIELD not in df.columns:
        raise ValueError(f"CSV must contain field: {EVENT_ID_FIELD}")
    return df

def group_events_by_id(df: pd.DataFrame) -> Dict[str, List[dict]]:
    event_groups = {}
    for _, row in df.iterrows():
        eid = str(row[EVENT_ID_FIELD])
        alert_dict = row.to_dict()
        if eid not in event_groups:
            event_groups[eid] = []
        event_groups[eid].append(alert_dict)
    return event_groups

# ====================== LLM Call ======================
def call_llm(session: requests.Session, prompt: str) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.5,
        "max_tokens": 4096,
    }
    last_err = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.post(API_URL, json=payload, timeout=TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            last_err = e
            if attempt < MAX_RETRIES:
                time.sleep(1.5 ** attempt)
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                time.sleep(1.5 ** attempt)

    return f"Analysis failed: {str(last_err)}"

# ====================== LLM Analysis ======================
def judge_event_by_llm(event_alerts: List[dict]) -> str:
    alert_texts = []
    for idx, alert in enumerate(event_alerts, 1):
        alert_str = json.dumps(alert, ensure_ascii=False)
        alert_texts.append(f"Alert {idx}: {alert_str}")
    event_context = "\n".join(alert_texts)

    prompt = f"""You are an experienced cybersecurity threat analyst specializing in attack investigation and kill chain reconstruction.

Below is a group of alerts belonging to the same security incident, likely from the same attack campaign.

[Security Incident Alerts]
{event_context}

Please analyze the incident and complete the following tasks:

1. Authenticity Judgment
Determine if this incident represents a real attack.

2. Attack Phase Identification
Identify the attack stages and map them to alert behaviors.

3. Kill Chain Construction
Reconstruct the full attack chain in chronological order and describe attacker behavior.

Return result in JSON format:

{{
"Is Real Attack": "Yes | No | Uncertain",
"Attack Phases": [],
"Attack Chain": [],
"Attack Process Description": ""
}}
"""

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=1, pool_maxsize=1)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    try:
        return call_llm(session, prompt)
    finally:
        session.close()

def save_judged_result(origin_df: pd.DataFrame, judge_results: Dict[str, str], output_path: str):
    df = origin_df.copy()
    df["Analysis Result"] = df[EVENT_ID_FIELD].astype(str).map(judge_results)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Analysis complete. Results saved to: {output_path}")

# ====================== Main Pipeline ======================
def run_alert_judge(input_csv: str, output_csv: str) -> None:
    print("Starting alert incident analysis...")
    df = load_alert_data(input_csv)
    print(f"Loaded {len(df)} alerts")

    event_groups = group_events_by_id(df)
    print(f"Identified {len(event_groups)} unique incidents\n")

    judge_results = {}
    for eid, alerts in event_groups.items():
        label = judge_event_by_llm(alerts)
        judge_results[eid] = label
        print(f"Incident {eid} → {label}")

    save_judged_result(df, judge_results, output_csv)

# ====================== Test ======================
def generate_test_csv():
    data = {
        "event_id": ["E1001", "E1001", "E1002", "E1003", "E1003"],
        "time": ["2025-01-01 20:00", "2025-01-01 20:01", "2025-01-01 20:05", "2025-01-01 20:10", "2025-01-01 20:11"],
        "s_ip": ["192.168.1.1", "192.168.1.1", "10.0.0.2", "172.16.0.5", "172.16.0.5"],
        "d_ip": ["10.0.0.5", "10.0.0.5", "10.0.0.10", "10.0.0.15", "10.0.0.15"],
        "type": ["Port Scan", "Abnormal Login", "Normal Flow", "Brute Force", "Multiple Failures"],
        "level": ["High", "High", "Low", "High", "Medium"]
    }
    df = pd.DataFrame(data)
    df.to_csv("test_alert_data.csv", index=False, encoding="utf-8")
    print("Test file generated: test_alert_data.csv\n")

# ====================== Run ======================
if __name__ == '__main__':
    generate_test_csv()
    run_alert_judge(
        input_csv="test_alert_data.csv",
        output_csv="test_alert_data_analyzed.csv"
    )