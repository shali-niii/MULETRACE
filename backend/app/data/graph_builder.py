
from pathlib import Path
import pandas as pd
import networkx as nx


# Project paths
BASE_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = (
    BASE_DIR
    / "datasets"
    / "synthetic"
    / "combined"
    / "20K_fanin200cycle200"
)

OUTPUT_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_graph():

    print("Loading AMLSim datasets...")

    nodes = pd.read_csv(DATA_DIR / "nodes.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")

    # Create a directed multigraph
    G = nx.MultiDiGraph()

    print("Adding account nodes...")

    # Add account information as node attributes
    for row in nodes.itertuples(index=False):

        G.add_node(
            int(row.nodeid),
            isFraud=int(row.isFraud),
            init_balance=float(row.init_balance),
            fraudStep=int(row.fraudStep)
        )

    print("Adding transaction edges...")

    # Preserve every transaction as a separate edge
    for transaction_id, row in enumerate(
        transactions.itertuples(index=False)
    ):

        G.add_edge(
            int(row.sourceNodeId),
            int(row.targetNodeId),
            key=transaction_id,
            transaction_id=transaction_id,
            amount=float(row.value),
            time=int(row.time)
        )

    print("\n========== GRAPH STATISTICS ==========")

    print("Graph type:", type(G).__name__)
    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())

    print("Fraud-labelled nodes:", sum(
        data["isFraud"] == 1
        for _, data in G.nodes(data=True)
    ))

    print("Self-loops:", nx.number_of_selfloops(G))

    print(
        "Unique directed account pairs:",
        G.number_of_edges() - sum(
            G.number_of_edges(u, v) - 1
            for u, v in set(G.edges())
            if G.number_of_edges(u, v) > 1
        )
    )

    # Save graph
    output_path = OUTPUT_DIR / "amlsim_graph.graphml"

    nx.write_graphml(G, output_path)

    print("\nGraph saved successfully:")
    print(output_path)

    print("\nGraph construction completed!")

    return G


if __name__ == "__main__":
    build_graph()
