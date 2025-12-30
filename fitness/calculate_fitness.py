# File: fitness/calculate_fitness.py

"""
Unified Fitness Function for WSN Clustering Optimization

Formula:
    FF = m1*y1 + m2*y2 + m3*y3 + m4*y4 + m5*y5 + m6*y6 + m7*y7

Each subfunction (y1 to y7) is modular, representing one clustering quality metric.
Lower fitness values indicate better clustering solutions.
"""

import numpy as np
from config import Config, NORMALIZED_FITNESS_WEIGHTS, FITNESS_PENALTY

from .y1_optimal_cluster_ratio import y1_optimal_cluster_ratio
from .y2_energy_ratio import y2_energy_ratio
from .y3_intra_cluster_distance_quality import y3_intra_cluster_distance_quality
from .y4_cluster_to_bs_distance import y4_cluster_to_bs_distance
from .y5_intra_cluster_distance import y5_intra_cluster_distance
from .y6_inter_cluster_distance import y6_inter_cluster_distance
from .y7_load_imbalance import y7_load_imbalance

def calculate_fitness(network, weights=None, return_all=False):
    """
    Calculate the overall clustering fitness score for a given network configuration.

    Args:
        network: Network object with nodes, CHs, assignments.
        weights: Optional list of 7 float weights [m1, ..., m7].

    Returns:
        float: Combined fitness score (lower is better).
    """

    if weights is None:
        weights = NORMALIZED_FITNESS_WEIGHTS

    # Extract necessary network details
    node_positions = np.array([(n.x, n.y) for n in network.nodes])
    node_energies = [n.energy for n in network.nodes]
    base_station_pos = Config.BS_POSITION
    area_length = Config.NETWORK_SIZE

    # Identify alive CHs and members
    ch_nodes = [n for n in network.nodes if n.is_alive and n.is_ch]
    ch_ids = [n.id for n in ch_nodes]
    ch_indices = [i for i, n in enumerate(network.nodes) if n.is_alive and n.is_ch]
    ch_positions = [node_positions[i] for i in ch_ids]
    alive_nodes = [n for n in network.nodes if n.is_alive]

    # Estimate CH candidate count: nodes with energy ≥ average
    ch_candidate_count = len([
        node for node in alive_nodes if node.energy >= network.avg_energy()
    ])

    # Build cluster membership map: {CH_id → [member_node_ids]}
    clusters = {}
    for node in network.nodes:
        if node.is_alive and not node.is_ch and node.cluster_id in ch_ids:
            clusters.setdefault(node.cluster_id, []).append(node.id)

    # Map CH global ID to local CH index (used in assignments)
    ch_id_to_local = {node.id: i for i, node in enumerate(ch_nodes)}

    alive_positions = []
    node_assignments = []

    for node in network.nodes:
        if not node.is_alive:
            continue

        alive_positions.append((node.x, node.y))

        if node.is_ch:
            node_assignments.append(-1)  # No CH assigned
        else:
            node_assignments.append(ch_id_to_local.get(node.cluster_id, -1))

    # Compute each sub-objective y1 to y7
    y1 = y1_optimal_cluster_ratio(len(ch_nodes), ch_candidate_count, len(alive_nodes))
    y2 = y2_energy_ratio(node_energies, ch_indices)
    y3 = y3_intra_cluster_distance_quality(clusters, node_positions, ch_ids)
    y4 = y4_cluster_to_bs_distance(ch_positions, base_station_pos, area_length)
    y5 = y5_intra_cluster_distance(alive_positions, ch_positions, node_assignments, area_length)
    y6 = y6_inter_cluster_distance(ch_positions, area_length)
    y7 = y7_load_imbalance(network)

    # Optional: print debug info
    # print(f"y1 = {y1}")
    # print(f"y2 = {y2}")
    # print(f"y3 = {y3}")
    # print(f"y4 = {y4}")
    # print(f"y5 = {y5}")
    # print(f"y6 = {y6}")
    # print(f"y7 = {y7}")

    # Final weighted fitness score
    fitness = sum([
        weights[0] * y1,
        weights[1] * y2,
        weights[2] * y3,
        weights[3] * y4,
        weights[4] * y5,
        weights[5] * y6,
        weights[6] * y7,
    ])

    if return_all:
        return fitness, (y1, y2, y3, y4, y5, y6, y7)
    return fitness