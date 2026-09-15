import math
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns

def analyzeNet(G):
    N = G.number_of_nodes()
    if N == 0:
        print("Graph is empty.")
        return

    print("---------------------------------------------------")
    print("General properties of the network")
    print("---------------------------------------------------")
    print("Nodes:", G.number_of_nodes())
    print("Edges:", G.number_of_edges())
    print("Density:", nx.density(G)) # -> 2*#edges/(#nodes*(#nodes-1))

    degrees = [d for _, d in G.degree()]
    weighted_degree = dict(G.degree(weight="weight"))
    kmean = sum(degrees) / N
    kmean2 = sum(d * d for d in degrees) / N
    # variation coefficient of the degree distribution
    cv = math.sqrt(kmean2 - kmean**2) / kmean if kmean > 0 else 0

    print("k-mean:", kmean)
    print("Second moment of the degree distribution:", kmean2)
    print("Weighted degree:", weighted_degree)
    print("coefficient of variation:", cv)
    print("number of connected components:", nx.number_connected_components(G))
    print("size of connected components:")
    for cc in nx.connected_components(G):
        print(len(cc))
    
    #plt.figure(figsize=(9, 5), dpi=100)

    #all_vals = np.concatenate([np.array(degrees), np.array(list(weighted_degree.values()))])
    #bins = np.linspace(all_vals.min(), all_vals.max(), 31)

    #plt.hist(degrees, bins=bins, density=True, alpha=0.5)
    #plt.hist(list(weighted_degree.values()), bins=bins, density=True, alpha=0.5)
    #plt.hist(degrees, bins=30, alpha=0.5, label='net degrees distribution', color='royalblue')
    #plt.hist(weighted_degree.values(), bins=30, alpha=0.5, label='net weighted degrees distribution', color='darkorange')

    #plt.title('Confronto Diretto (Stessi Bins)', fontsize=14, pad=15)
    #plt.xlabel("Degree", labelsize=12)
    #plt.ylabel("Count", labelsize=12)
    #plt.legend(loc='upper right', fontsize=11)

    #plt.tight_layout()
    #plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    weighted_degree_list = list(dict(G.degree(weight="weight")).values())

    axes[0].hist(degrees, bins=30, color="royalblue", alpha=0.7)
    axes[0].set_title("Unweighted degree")
    axes[0].set_xlabel("Degree")
    axes[0].set_ylabel("Count")

    axes[1].hist(weighted_degree_list, bins=30, color="darkorange", alpha=0.7)
    axes[1].set_title("Weighted degree")
    axes[1].set_xlabel("Weighted degree")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    plt.show()

def count_IS_by_group(G, state, group_name="patient"):

    counts={
        "I_patient": 0,
        "I_staff": 0,
        "S_patient": 0,
        "S_staff": 0,
        "tot_staff": 0,
        "tot_patient": 0
    }

    for n in G.nodes():
        if G.nodes[n].get("group") == group_name:
            counts["tot_patient"] += 1
            if state[n] == 1:
                counts["I_patient"] += 1
            else:
                counts["S_patient"] += 1
        else:
            counts["tot_staff"] += 1
            if state[n] ==1:
                counts["I_staff"] += 1
            else:
                counts["I_staff"] += 1   
            
    return counts