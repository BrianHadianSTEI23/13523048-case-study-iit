import json
import re
from collections import Counter, defaultdict
from statistics import mean
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from collections import defaultdict
import networkx as nx


def normalize_path(path: str) -> str:
    parts = path.strip("/").split("/")
    normalized = []
    for p in parts:
        # Treat numbers, UUID-like, and ":id" tokens as {id}
        if p.isdigit() or re.fullmatch(r"[0-9a-fA-F-]+", p) or p.startswith(":id"):
            normalized.append("{id}")
        else:
            normalized.append(p)
    return "/".join(normalized)


def load_logs(file_path: str):
    logs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                outer = json.loads(line)
                if "log" not in outer:
                    continue
                inner_str = outer["log"]
                try:
                    inner = json.loads(inner_str)
                    # normalize path if present
                    if "path" in inner.get("message", {}):
                        inner["message"]["path"] = normalize_path(inner["message"]["path"])
                    logs.append(inner)
                except json.JSONDecodeError:
                    continue
            except json.JSONDecodeError:
                continue
    return logs


def count_endpoints(logs):
    paths = [log["message"]["path"] for log in logs if "path" in log["message"]]
    return Counter(paths)


def user_flows(logs):
    user_logs = defaultdict(list)
    for log in logs:
        msg = log["message"]
        if "userId" in msg and "path" in msg:
            user_logs[msg["userId"]].append((log["timestamp"], msg["path"]))
    
    flows = {}
    for user, entries in user_logs.items():
        sorted_entries = sorted(entries, key=lambda x: x[0])
        flows[user] = [path for _, path in sorted_entries]
    return flows


def avg_duration_per_endpoint(logs):
    durations = defaultdict(list)
    for log in logs:
        msg = log["message"]
        if "path" in msg and "duration" in msg:
            durations[msg["path"]].append(msg["duration"])
    return {path: mean(times) for path, times in durations.items()}

def categorize_by_time_and_api(logs, interval_minutes=5):
    buckets = defaultdict(lambda: defaultdict(int))

    for log in logs:
        msg = log.get("message", {})
        if "path" not in msg or "timestamp" not in log:
            continue

        # normalize API path (remove IDs like /api/course/123 -> /api/course/{id})
        path = msg["path"].split("/")
        normalized_path = "/".join(
            p if not (p.isdigit() or (len(p) > 0 and p.replace("-", "").isalnum())) else "{id}"
            for p in path if p
        )

        # convert timestamp to datetime
        ts = datetime.fromisoformat(log["timestamp"].replace("Z", "+00:00"))

        # round timestamp to bucket
        bucket_start = ts - timedelta(
            minutes=ts.minute % interval_minutes,
            seconds=ts.second,
            microseconds=ts.microsecond
        )

        buckets[bucket_start][normalized_path] += 1

    return buckets

def categorize_by_hour_of_day_and_api(logs):
    """
    Group API accesses by hour of the day (0-23), ignoring the date.
    """
    buckets = defaultdict(lambda: defaultdict(int))

    for log in logs:
        msg = log.get("message", {})
        if "path" not in msg or "timestamp" not in log:
            continue

        # normalize API path
        path = msg["path"].split("/")
        normalized_path = "/".join(
            p if not (p.isdigit() or (len(p) > 0 and p.replace("-", "").isalnum())) else "{id}"
            for p in path if p
        )

        # extract hour (ignore day)
        ts = datetime.fromisoformat(log["timestamp"].replace("Z", "+00:00"))
        hour_of_day = ts.hour  # 0-23

        buckets[hour_of_day][normalized_path] += 1

    return buckets

# -------------------------------
# Visualization
# -------------------------------
def plot_endpoint_frequency(counter: Counter):
    paths, counts = zip(*counter.most_common())
    plt.figure(figsize=(10, 5))
    plt.barh(paths, counts)
    plt.xlabel("Count", fontsize = 5)
    plt.ylabel("Endpoint", fontsize = 5)
    plt.title("Frequency of API Endpoints")
    # Tick labels with smaller font
    plt.xticks(fontsize=5)
    plt.yticks(fontsize=5)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def plot_avg_duration(durations: dict):
    paths = list(durations.keys())
    avg_times = list(durations.values())
    plt.figure(figsize=(10, 5))
    plt.barh(paths, avg_times)
    plt.xlabel("Average Duration (ms)", fontsize = 10)
    plt.ylabel("Endpoint", fontsize = 10)
    plt.title("Average Response Time per Endpoint")
    plt.xticks(fontsize=5)
    plt.yticks(fontsize=5)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def plot_user_flows(flows: dict):
    G = nx.DiGraph()
    edge_weights = Counter()

    # Build graph with weighted edges
    for user, seq in flows.items():
        for i in range(len(seq) - 1):
            edge_weights[(seq[i], seq[i+1])] += 1
            G.add_edge(seq[i], seq[i+1])

    plt.figure(figsize=(14, 10))

    # spring_layout with stronger spacing (k factor ↑)
    pos = nx.spring_layout(G, k=2.0, iterations=200)

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_size=1000, node_color="lightblue")

    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=5, font_weight="bold")

    # Draw edges with thickness based on weight
    all_weights = [edge_weights[edge] for edge in G.edges()]
    nx.draw_networkx_edges(
        G, pos,
        edgelist=edge_weights.keys(),
        width=[w * 0.01 for w in all_weights],  # scale thickness
        arrows=True,
        arrowstyle="->",
        arrowsize=15
    )

    plt.title("User Flow Between Endpoints (Weighted)")
    plt.axis("off")
    plt.show()


def plot_api_usage(buckets):
    """
    Plot API usage across time buckets as bar charts.
    """
    # collect all unique APIs
    all_apis = sorted({api for apis in buckets.values() for api in apis})

    # prepare data
    times = sorted(buckets.keys())
    api_counts = {api: [] for api in all_apis}

    for t in times:
        for api in all_apis:
            api_counts[api].append(buckets[t].get(api, 0))

    # stacked bar plot
    fig, ax = plt.subplots(figsize=(12, 6))

    bottom = [0] * len(times)
    for api in all_apis:
        ax.bar(times, api_counts[api], bottom=bottom, label=api, width=0.01*len(times))
        bottom = [b + c for b, c in zip(bottom, api_counts[api])]

    ax.set_xlabel("Time bucket", fontsize = 10)
    ax.set_ylabel("API Calls", fontsize = 10)
    ax.set_title("API Usage Over Time")
    plt.xticks(fontsize=5)
    plt.yticks(fontsize=5)
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def plot_api_usage_by_hour_of_day(buckets):
    """
    Plot a grouped bar chart of API usage per hour of day.
    """
    hours = sorted(buckets.keys())
    apis = sorted({api for bucket in buckets.values() for api in bucket.keys()})

    # prepare data
    data = {api: [buckets[h].get(api, 0) for h in hours] for api in apis}

    x = range(len(hours))
    width = 0.8 / len(apis)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, api in enumerate(apis):
        ax.bar(
            [xi + i * width for xi in x],
            data[api],
            width,
            label=api
        )

    # format x-axis
    ax.set_xticks([xi + width * (len(apis) / 2) for xi in x])
    ax.set_xticklabels([f"{h:02d}:00" for h in hours], rotation=45, ha="right")

    ax.set_ylabel("API Calls", fontsize = 10)
    ax.set_xlabel("Hour of Day", fontsize = 10)
    plt.xticks(fontsize=5)
    plt.yticks(fontsize=5)
    ax.set_title("API Usage by Hour of Day (Aggregated Across Days)")
    ax.legend()

    plt.tight_layout()
    plt.show()

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    file_path = "hmif_app_be_logs_1.log"
    logs = load_logs(file_path)

    freq = count_endpoints(logs)
    print("Endpoint frequency:", freq)
    plot_endpoint_frequency(freq)

    durations = avg_duration_per_endpoint(logs)
    print("Average duration:", durations)
    plot_avg_duration(durations)

    flows = user_flows(logs)
    print("User flows (first 1-2 users):", dict(list(flows.items())[:2]))
    plot_user_flows(flows)

    buckets = categorize_by_time_and_api(logs, interval_minutes=10)
    plot_api_usage(buckets)

    buckets = categorize_by_hour_of_day_and_api(logs)
    plot_api_usage_by_hour_of_day(buckets)

