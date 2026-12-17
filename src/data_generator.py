
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 42
TOTAL_NORMAL = 5000
TOTAL_ANOMALIES = 1000


def generate_normal_traffic(rng, count):
    """Generate simulated normal network connections."""

    return pd.DataFrame({
        "duration": rng.exponential(2.0, count),
        "src_bytes": rng.lognormal(7, 1, count),
        "dst_bytes": rng.lognormal(7.5, 1, count),
        "packets": rng.poisson(15, count) + 1,
        "failed_logins": rng.binomial(1, 0.02, count),
        "connection_count": rng.poisson(4, count) + 1,
        "unique_dst_ports": rng.poisson(2, count) + 1,
        "protocol_tcp": rng.binomial(1, 0.75, count),
        "protocol_udp": rng.binomial(1, 0.20, count),
        "protocol_icmp": rng.binomial(1, 0.05, count),
        "label": "normal"
    })


def generate_anomalous_traffic(rng, count):
    """Generate simulated suspicious network connections."""

    data = pd.DataFrame({
        "duration": rng.exponential(12, count),
        "src_bytes": rng.lognormal(11, 1.5, count),
        "dst_bytes": rng.lognormal(3, 1.2, count),
        "packets": rng.poisson(120, count) + 1,
        "failed_logins": rng.binomial(8, 0.7, count),
        "connection_count": rng.poisson(35, count) + 1,
        "unique_dst_ports": rng.poisson(15, count) + 1,
        "protocol_tcp": rng.binomial(1, 0.65, count),
        "protocol_udp": rng.binomial(1, 0.25, count),
        "protocol_icmp": rng.binomial(1, 0.10, count),
        "label": "anomaly"
    })

    return data


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    normal = generate_normal_traffic(rng, TOTAL_NORMAL)
    anomalies = generate_anomalous_traffic(rng, TOTAL_ANOMALIES)

    dataset = pd.concat(
        [normal, anomalies],
        ignore_index=True
    )

    dataset = dataset.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    output_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "network_traffic.csv"

    dataset.to_csv(output_path, index=False)

    print("Dataset generated successfully!")
    print(f"Total records: {len(dataset)}")
    print(f"Normal records: {(dataset['label'] == 'normal').sum()}")
    print(f"Anomaly records: {(dataset['label'] == 'anomaly').sum()}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
