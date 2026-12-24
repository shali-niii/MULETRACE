import pandas as pd
import networkx as nx

from pathlib import Path
from collections import Counter

from backend.app.investigation.flow_tracer import FlowTracer


CSV_PATH = Path(
    "datasets/synthetic/combined/20K_fanin200cycle200/transactions.csv"
)

GRAPH_PATH = Path(
    "datasets/processed/amlsim/amlsim_graph.graphml"
)


def load_original_transactions():

    df = pd.read_csv(CSV_PATH)

    # Standardize column names
    df["sourceNodeId"] = df["sourceNodeId"].astype(str)
    df["targetNodeId"] = df["targetNodeId"].astype(str)
    df["value"] = df["value"].astype(float)
    df["time"] = df["time"].astype(int)

    return df


def build_graph_transaction_map(graph):

    transaction_map = {}

    for source, target, key, data in graph.edges(
        keys=True,
        data=True
    ):

        transaction_id = str(data.get("transaction_id"))

        transaction_map[transaction_id] = {
            "From": str(source),
            "To": str(target),
            "Amount": float(data.get("amount", 0)),
            "Time": int(data.get("time"))
        }

    return transaction_map


def validate_transaction(tx, transaction_map, csv_records):

    transaction_id = str(tx["Transaction ID"])

    # Check transaction ID exists in GraphML
    if transaction_id not in transaction_map:
        return False, "Transaction ID missing from GraphML"

    graph_tx = transaction_map[transaction_id]

    # Check transaction details against GraphML
    if graph_tx["From"] != tx["From"]:
        return False, "Source account mismatch"

    if graph_tx["To"] != tx["To"]:
        return False, "Destination account mismatch"

    if graph_tx["Amount"] != float(tx["Amount"]):
        return False, "Amount mismatch"

    if graph_tx["Time"] != int(tx["Time"]):
        return False, "Timestamp mismatch"

    # Check transaction against original CSV
    signature = (
        tx["From"],
        tx["To"],
        float(tx["Amount"]),
        int(tx["Time"])
    )

    if signature not in csv_records:
        return False, "Transaction not found in original CSV"

    return True, "Valid"


def validate_paths(paths, transaction_map, csv_records):

    checked = 0
    valid = 0
    errors = []

    for path_num, result in enumerate(paths, start=1):

        for tx in result["Transactions"]:

            checked += 1

            is_valid, message = validate_transaction(
                tx,
                transaction_map,
                csv_records
            )

            if is_valid:
                valid += 1
            else:
                errors.append(
                    f"Path {path_num}, "
                    f"Transaction {tx['Transaction ID']}: {message}"
                )

    return checked, valid, errors


def main():

    print("\nLoading original AMLSim transactions...")

    original_df = load_original_transactions()

    csv_records = Counter(
        zip(
            original_df["sourceNodeId"],
            original_df["targetNodeId"],
            original_df["value"],
            original_df["time"]
        )
    )

    print("Original CSV transactions:", len(original_df))

    print("\nLoading transaction graph...")

    graph = nx.read_graphml(GRAPH_PATH)

    transaction_map = build_graph_transaction_map(graph)

    print("Graph transactions:", len(transaction_map))

    tracer = FlowTracer()

    account_id = "2052"
    max_hops = 3

    print("\nTracing forward transactions...")

    forward_paths, forward_truncated = tracer.trace_forward(
        account_id,
        max_hops=max_hops
    )

    print("\nTracing backward transactions...")

    backward_paths, backward_truncated = tracer.trace_backward(
        account_id,
        max_hops=max_hops
    )

    # Validate forward paths
    print("\n========== FORWARD VALIDATION ==========")

    forward_checked, forward_valid, forward_errors = validate_paths(
        forward_paths,
        transaction_map,
        csv_records
    )

    print("Transactions checked:", forward_checked)
    print("Valid transactions:", forward_valid)
    print("Errors:", len(forward_errors))

    # Validate backward paths
    print("\n========== BACKWARD VALIDATION ==========")

    backward_checked, backward_valid, backward_errors = validate_paths(
        backward_paths,
        transaction_map,
        csv_records
    )

    print("Transactions checked:", backward_checked)
    print("Valid transactions:", backward_valid)
    print("Errors:", len(backward_errors))

    # Display errors
    all_errors = forward_errors + backward_errors

    if all_errors:

        print("\n========== VALIDATION ERRORS ==========")

        for error in all_errors:
            print(error)

    # Final result
    print("\n========== FINAL RESULT ==========")

    total_checked = forward_checked + backward_checked
    total_valid = forward_valid + backward_valid

    print("Total transaction checks:", total_checked)
    print("Total valid checks:", total_valid)
    print("Total errors:", len(all_errors))

    if not all_errors:
        print("\nALL TRACED TRANSACTIONS EXIST IN THE ORIGINAL CSV.")

    else:
        print("\nVALIDATION FAILED.")

    if forward_truncated or backward_truncated:
        print(
            "\nWARNING: Path limit reached. "
            "Validation may be incomplete."
        )


if __name__ == "__main__":
    main()