
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "synthetic"
    / "combined"
    / "20K_fanin200cycle200"
    / "transactions.csv"
)


def detect_fan_in(tx, threshold=10):
    """
    Detect accounts receiving transactions
    from at least 'threshold' distinct senders.
    """

    fan_in = (
        tx.groupby("targetNodeId")
        .agg(
            unique_senders=("sourceNodeId", "nunique"),
            incoming_transactions=("sourceNodeId", "size"),
            total_received=("value", "sum")
        )
        .reset_index()
    )

    return fan_in[
        fan_in["unique_senders"] >= threshold
    ].sort_values("unique_senders", ascending=False)


def detect_fan_out(tx, threshold=10):
    """
    Detect accounts sending transactions
    to at least 'threshold' distinct receivers.
    """

    fan_out = (
        tx.groupby("sourceNodeId")
        .agg(
            unique_receivers=("targetNodeId", "nunique"),
            outgoing_transactions=("targetNodeId", "size"),
            total_sent=("value", "sum")
        )
        .reset_index()
    )

    return fan_out[
        fan_out["unique_receivers"] >= threshold
    ].sort_values("unique_receivers", ascending=False)


def main():

    print("Loading transaction data...")
    tx = pd.read_csv(DATA_PATH)

    print("\nDetecting fan-in patterns...")
    fan_in = detect_fan_in(tx)

    print("\nTop fan-in accounts:")
    print(fan_in.head(10).to_string(index=False))

    print("\nDetecting fan-out patterns...")
    fan_out = detect_fan_out(tx)

    print("\nTop fan-out accounts:")
    print(fan_out.head(10).to_string(index=False))

    output_dir = BASE_DIR / "datasets" / "processed" / "amlsim"
    output_dir.mkdir(parents=True, exist_ok=True)

    fan_in.to_csv(output_dir / "fan_in_results.csv", index=False)
    fan_out.to_csv(output_dir / "fan_out_results.csv", index=False)

    print("\nDetection completed.")
    print("Fan-in accounts detected:", len(fan_in))
    print("Fan-out accounts detected:", len(fan_out))


if __name__ == "__main__":
    main()
