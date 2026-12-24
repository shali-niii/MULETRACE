import networkx as nx
import pandas as pd

from pathlib import Path


GRAPH_PATH = Path(
    "datasets/processed/amlsim/amlsim_graph.graphml"
)


class TransactionTracer:

    def __init__(self):

        print("Loading MULETRACE transaction graph...")

        self.graph = nx.read_graphml(GRAPH_PATH)

        print("Transaction graph loaded successfully.")
        print(f"Accounts: {self.graph.number_of_nodes()}")
        print(f"Transactions: {self.graph.number_of_edges()}")

    def trace_account(self, account_id):

        account_id = str(account_id)

        if account_id not in self.graph:
            print(f"Account {account_id} not found.")
            return

        print("\n" + "=" * 60)
        print("          MULETRACE TRANSACTION INVESTIGATION")
        print("=" * 60)

        print(f"\nAccount ID: {account_id}")

        # Incoming transactions
        incoming = []

        for source, target, key, data in self.graph.in_edges(
            account_id,
            keys=True,
            data=True
        ):
            incoming.append({
                "Transaction ID": data.get("transaction_id"),
                "Sender": source,
                "Receiver": target,
                "Amount": data.get("amount"),
                "Time": data.get("time")
            })

        # Outgoing transactions
        outgoing = []

        for source, target, key, data in self.graph.out_edges(
            account_id,
            keys=True,
            data=True
        ):
            outgoing.append({
                "Transaction ID": data.get("transaction_id"),
                "Sender": source,
                "Receiver": target,
                "Amount": data.get("amount"),
                "Time": data.get("time")
            })

        incoming_df = pd.DataFrame(incoming)
        outgoing_df = pd.DataFrame(outgoing)

        print("\nINCOMING TRANSACTIONS")
        print("-" * 60)

        if not incoming_df.empty:
            print(incoming_df.to_string(index=False))
        else:
            print("No incoming transactions.")

        print("\nOUTGOING TRANSACTIONS")
        print("-" * 60)

        if not outgoing_df.empty:
            print(outgoing_df.to_string(index=False))
        else:
            print("No outgoing transactions.")

        # Summary
        print("\nTRANSACTION SUMMARY")
        print("-" * 60)

        print(f"Incoming transactions: {len(incoming_df)}")
        print(f"Outgoing transactions: {len(outgoing_df)}")

        print(
            f"Total incoming amount: "
            f"{pd.to_numeric(incoming_df['Amount'], errors='coerce').sum() if not incoming_df.empty else 0}"
        )

        print(
            f"Total outgoing amount: "
            f"{pd.to_numeric(outgoing_df['Amount'], errors='coerce').sum() if not outgoing_df.empty else 0}"
        )


if __name__ == "__main__":

    tracer = TransactionTracer()

    account_id = input("\nEnter Account ID: ")

    tracer.trace_account(account_id)