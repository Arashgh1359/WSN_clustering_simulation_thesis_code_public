# File: fitness/y5_intra_cluster_distance.py

"""
y5: Minimize Intra-cluster Distances
This function computes the average distance between alive sensor nodes and their assigned CHs,
normalized by half of the expected CH spacing in a grid-like layout.

- avg_node_to_ch_distance: average distance from nodes to their assigned CH
- normalization factor: half of expected CH spacing (D_th / 2)
    D_th = area_length / sqrt(number_of_CHs)
- y5 = avg_node_to_ch_distance / (D_th / 2)

Lower y5 ⇒ better intra-cluster compactness.
"""

import numpy as np
from config import FITNESS_PENALTY

def y5_intra_cluster_distance(alive_nodes, cluster_heads, node_assignments, area_length=100):
    """
    Parameters:
        alive_nodes (List[Tuple[float, float]]): Positions of alive sensor nodes.
        cluster_heads (List[Tuple[float, float]]): Positions of cluster heads.
        node_assignments (List[int]): Index of CH assigned to each node (-1 if not assigned).
        area_length (float): Side length of network field (for expected CH spacing).

    Returns:
        float: y5 value (lower is better)
    """
    M = len(alive_nodes)
    R = len(cluster_heads)

    # --- Check for valid inputs ---
    if M == 0 or R == 0:
        # No alive nodes or no CHs → impose penalty
        return FITNESS_PENALTY

    # 1) Compute average distance from nodes to their assigned CH
    total_distance = 0.0
    for idx, node_pos in enumerate(alive_nodes):
        ch_idx = node_assignments[idx]
        if 0 <= ch_idx < R:
            ch_pos = cluster_heads[ch_idx]
            total_distance += np.linalg.norm(np.array(node_pos) - np.array(ch_pos))
    avg_node_to_ch_distance = total_distance / M

    # 2) Normalization: use half of expected CH spacing (D_th / 2)
    # D_th = expected distance between CHs if distributed in grid
    normalization = (area_length / np.sqrt(R)) / 2.0

    # 3) Compute y5
    y5 = avg_node_to_ch_distance / normalization

    return y5
