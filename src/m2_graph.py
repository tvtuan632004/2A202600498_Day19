import os
import networkx as nx
import matplotlib.pyplot as plt


def build_graph(triples):
    G = nx.DiGraph()
    for subject, relation, obj in triples:
        G.add_node(subject)
        G.add_node(obj)
        G.add_edge(subject, obj, relation=relation)
    return G


def save_graph_image(G, path="outputs/graph.png"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(14, 9))
    pos = nx.spring_layout(G, seed=42, k=0.9)
    nx.draw(G, pos, with_labels=True, node_size=2500, font_size=9, arrows=True)
    edge_labels = nx.get_edge_attributes(G, "relation")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    plt.title("Knowledge Graph - Tech Company Corpus")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
