
from pathlib import Path
import networkx as nx
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]

GRAPH_PATH = (
    BASE_DIR / "datasets" / "processed" /
    "amlsim" / "amlsim_graph.graphml"
)

OUTPUT_DIR = BASE_DIR / "datasets" / "processed" / "amlsim"


def load_graph():
    print("Loading transaction graph...")

    multi_graph = nx.read_graphml(GRAPH_PATH)

    # Collapse parallel transactions into one directed
    # relationship for structural pattern detection.
    graph = nx.DiGraph()
    graph.add_nodes_from(multi_graph.nodes(data=True))

    for source, target in multi_graph.edges():
        graph.add_edge(source, target)

    print("Nodes:", graph.number_of_nodes())
    print("Unique directed edges:", graph.number_of_edges())

    return graph



def detect_cycles(graph, max_length=4, max_cycles=10000,
                  max_expansions=500000):

    print("\nDetecting cycles using bounded DFS...")

    nodes = sorted(graph.nodes(), key=str)
    node_order = {node: i for i, node in enumerate(nodes)}

    cycles = []
    expansions = 0
    truncated = False

    for start in nodes:

        path = [start]
        visited = {start}

        def dfs(current):

            nonlocal expansions, truncated

            if truncated or len(cycles) >= max_cycles:
                truncated = True
                return

            if len(path) >= max_length:
                return

            for neighbour in graph.successors(current):

                expansions += 1

                if expansions >= max_expansions:
                    truncated = True
                    return

                # Avoid counting the same cycle
                # from different starting nodes.
                if node_order[neighbour] < node_order[start]:
                    continue

                # Found a cycle back to the start.
                if neighbour == start and len(path) >= 2:
                    cycles.append(path.copy())
                    if len(cycles) >= max_cycles:
                        truncated = True
                        return
                    continue

                if neighbour in visited:
                    continue

                visited.add(neighbour)
                path.append(neighbour)

                dfs(neighbour)

                path.pop()
                visited.remove(neighbour)

                if truncated:
                    return

        dfs(start)

        if truncated:
            break

    results = pd.DataFrame([
        {
            "cycle_id": i + 1,
            "cycle_length": len(cycle),
            "accounts": " -> ".join(cycle + [cycle[0]])
        }
        for i, cycle in enumerate(cycles)
    ])

    print("Cycles found:", len(results))
    print("Search expansions:", expansions)
    print("Search truncated:", truncated)

    return results


def detect_layering(graph, threshold=2):
    """
    Identify intermediary accounts with multiple
    distinct upstream and downstream accounts.

    This is a structural layering candidate,
    not proof of actual fund transfer between paths.
    """

    print("\nDetecting layering candidates...")

    results = []

    for node in graph.nodes():

        upstream = list(graph.predecessors(node))
        downstream = list(graph.successors(node))

        if (
            len(upstream) >= threshold
            and len(downstream) >= threshold
        ):
            results.append({
                "account": node,
                "upstream_accounts": len(upstream),
                "downstream_accounts": len(downstream),
                "upstream_list": ", ".join(upstream),
                "downstream_list": ", ".join(downstream)
            })

    return pd.DataFrame(results).sort_values(
        by=["upstream_accounts", "downstream_accounts"],
        ascending=False
    )


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    graph = load_graph()

    # Cycle detection
    cycles = detect_cycles(graph)

    cycles.to_csv(
        OUTPUT_DIR / "cycle_results.csv",
        index=False
    )

    print("\nCycles detected:", len(cycles))

    # Layering detection
    layering = detect_layering(graph)

    layering.to_csv(
        OUTPUT_DIR / "layering_results.csv",
        index=False
    )

    print("Layering candidates detected:", len(layering))

    print("\nTop layering candidates:")

    if not layering.empty:
        print(layering.head(10).to_string(index=False))

    print("\nNetwork pattern detection completed.")


if __name__ == "__main__":
    main()
