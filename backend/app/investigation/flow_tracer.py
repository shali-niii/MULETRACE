import networkx as nx
import pandas as pd

from pathlib import Path
from collections import deque


GRAPH_PATH = Path("datasets/processed/amlsim/amlsim_graph.graphml")


class FlowTracer:

    def __init__(self):

        print("Loading MULETRACE transaction graph...")

        self.graph = nx.read_graphml(GRAPH_PATH)

        print("Graph loaded successfully.")
        print(f"Accounts: {self.graph.number_of_nodes()}")
        print(f"Transactions: {self.graph.number_of_edges()}")

    # --------------------------------------------------
    # FORWARD TRANSACTION FLOW
    # --------------------------------------------------

    def trace_forward(self, account_id, max_hops=3, max_paths=5000):

        account_id = str(account_id)

        if account_id not in self.graph:
            print("Account not found.")
            return [], False

        queue = deque([(account_id, [account_id], [])])

        results = []
        truncated = False

        while queue:

            current, account_path, transaction_path = queue.popleft()

            depth = len(transaction_path)

            if depth >= max_hops:
                continue

            edges = self.graph.out_edges(
                current,
                keys=True,
                data=True
            )

            for _, receiver, key, data in edges:

                # Prevent cycles
                if receiver in account_path:
                    continue

                time = int(data.get("time"))

                # Enforce chronological order
                if transaction_path:

                    previous_time = int(
                        transaction_path[-1]["Time"]
                    )

                    if time < previous_time:
                        continue

                transaction = {
                    "From": current,
                    "To": receiver,
                    "Transaction ID": data.get("transaction_id"),
                    "Amount": float(data.get("amount", 0)),
                    "Time": time,
                    "Hop": depth + 1
                }

                new_account_path = account_path + [receiver]

                new_transaction_path = (
                    transaction_path + [transaction]
                )

                results.append({
                    "Path": new_account_path,
                    "Transactions": new_transaction_path
                })

                if len(results) >= max_paths:
                    truncated = True
                    break

                queue.append((
                    receiver,
                    new_account_path,
                    new_transaction_path
                ))

            if truncated:
                break

        return results, truncated

    # --------------------------------------------------
    # BACKWARD TRANSACTION FLOW
    # --------------------------------------------------

    def trace_backward(self, account_id, max_hops=3, max_paths=5000):

        account_id = str(account_id)

        if account_id not in self.graph:
            print("Account not found.")
            return [], False

        queue = deque([(account_id, [account_id], [])])

        results = []
        truncated = False

        while queue:

            current, account_path, transaction_path = queue.popleft()

            depth = len(transaction_path)

            if depth >= max_hops:
                continue

            edges = self.graph.in_edges(
                current,
                keys=True,
                data=True
            )

            for sender, _, key, data in edges:

                # Prevent cycles
                if sender in account_path:
                    continue

                time = int(data.get("time"))

                # Enforce reverse chronological order
                if transaction_path:

                    previous_time = int(
                        transaction_path[-1]["Time"]
                    )

                    if time > previous_time:
                        continue

                transaction = {
                    "From": sender,
                    "To": current,
                    "Transaction ID": data.get("transaction_id"),
                    "Amount": float(data.get("amount", 0)),
                    "Time": time,
                    "Hop": depth + 1
                }

                new_account_path = account_path + [sender]

                new_transaction_path = (
                    transaction_path + [transaction]
                )

                results.append({
                    "Path": new_account_path,
                    "Transactions": new_transaction_path
                })

                if len(results) >= max_paths:
                    truncated = True
                    break

                queue.append((
                    sender,
                    new_account_path,
                    new_transaction_path
                ))

            if truncated:
                break

        return results, truncated

    # --------------------------------------------------
    # DISPLAY INVESTIGATION RESULTS
    # --------------------------------------------------

    def display_results(self, results, direction, truncated=False):

        print("\n" + "=" * 110)
        print(f"{direction.upper()} TRANSACTION FLOW")
        print("=" * 110)

        if not results:
            print("No valid chronological paths found.")
            return

        rows = []

        for path_num, result in enumerate(results, start=1):

            transactions = result["Transactions"]

            account_path = " -> ".join(result["Path"])

            transaction_ids = [
                str(tx["Transaction ID"])
                for tx in transactions
            ]

            transaction_times = [
                str(tx["Time"])
                for tx in transactions
            ]

            transaction_amounts = [
                float(tx["Amount"])
                for tx in transactions
            ]

            rows.append({
                "Path ID": path_num,
                "Account Path": account_path,
                "Transaction IDs": " -> ".join(transaction_ids),
                "Transaction Times": " -> ".join(transaction_times),
                "Transaction Amounts": " -> ".join(
                    f"{amount:.2f}"
                    for amount in transaction_amounts
                ),
                "Hops": len(transactions),
                "Total Amount": sum(transaction_amounts)
            })

        df = pd.DataFrame(rows)

        print(df.to_string(index=False))

        # --------------------------------------------------
        # SUMMARY
        # --------------------------------------------------

        print("\n" + "=" * 110)
        print("INVESTIGATION SUMMARY")
        print("=" * 110)

        print(f"Chronological paths found: {len(results)}")

        unique_accounts = set()

        for result in results:
            unique_accounts.update(result["Path"])

        print(f"Unique accounts involved: {len(unique_accounts)}")

        # Collect unique transactions across all paths
        unique_transactions = {}

        for result in results:

            for tx in result["Transactions"]:

                unique_transactions[tx["Transaction ID"]] = tx

        print(
            f"Unique transactions involved: "
            f"{len(unique_transactions)}"
        )

        unique_amount = sum(
            float(tx["Amount"])
            for tx in unique_transactions.values()
        )

        print(
            f"Unique transaction amount total: "
            f"{unique_amount:.2f}"
        )

        print("\nPaths by hop count:")

        print(
            df.groupby("Hops").size().to_string()
        )

        if truncated:

            print(
                "\nWARNING: Maximum path limit reached. "
                "Results may be incomplete."
            )


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    tracer = FlowTracer()

    account_id = input("\nEnter Account ID: ").strip()

    try:
        max_hops = int(
            input("Enter maximum hops (e.g. 3): ")
        )

        if max_hops < 1:
            raise ValueError

    except ValueError:
        print("Please enter a valid positive integer.")
        raise SystemExit(1)

    # Forward tracing
    forward_results, forward_truncated = tracer.trace_forward(
        account_id,
        max_hops=max_hops
    )

    tracer.display_results(
        forward_results,
        "forward",
        forward_truncated
    )

    # Backward tracing
    backward_results, backward_truncated = tracer.trace_backward(
        account_id,
        max_hops=max_hops
    )

    tracer.display_results(
        backward_results,
        "backward",
        backward_truncated
    )