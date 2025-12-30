# File: fitness/y3_intra_cluster_distance_quality.py

"""
y₃: Intra-cluster Distance Quality

This function evaluates how well SNs are grouped around their CHs,
by comparing the average distance of SNs to their CH and the minimum such distance,
normalized per cluster.

Formula:
    y3 = (1/R) * ∑ [ (1/|CN_q|) * ∑ d(j, CH_q) ] / min d(j, CH_q)

Where:
    R: number of CHs
    |CN_q|: number of members in cluster q
    d(j, CH_q): Euclidean distance between node j and its CH_q

A lower value indicates better cluster compactness.
"""

import numpy as np
from config import FITNESS_PENALTY

def y3_intra_cluster_distance_quality(clusters, node_positions, ch_indices):
    """
    Parameters:
        clusters (Dict[int, List[int]]): Mapping from CH index to list of node indices
        node_positions (np.ndarray): (N, 2) array of (x, y) coordinates of all nodes
        ch_indices (List[int]): Indices of current cluster heads

    Returns:
        float: y₃ value (lower is better)
    """
    R = len(ch_indices)
    if R == 0:
        #return float('inf')
        return FITNESS_PENALTY  # e.g. 1e6 or a calibrated high constant

    total_ratio = 0.0

    for ch_index in ch_indices:
        members = clusters.get(ch_index, [])
        if not members:
            continue

        # Compute all distances from members to their CH
        distances = [
            np.linalg.norm(np.array(node_positions[node_idx]) - np.array(node_positions[ch_index]))
            for node_idx in members
        ]

        if not distances or min(distances) == 0:
            continue  # Skip problematic clusters

        avg_distance = np.mean(distances)
        min_distance = min(distances)

        ratio = avg_distance / min_distance
        total_ratio += ratio

    return total_ratio / R  # Average over all CHs
