# File: fitness/y7_load_imbalance.py

"""
Subfunction y7: Load Imbalance Ratio

Formula:
    y7 = max(|CN_q|) / ( (1/R) * sum_q(|CN_q|) )

    Where:
        |CN_q| = number of nodes assigned to cluster head q
        R = number of CHs

    This function reflects load balancing among CHs.
    A value close to 1 indicates fair distribution.
"""

def y7_load_imbalance(network):
    """
    Compute y7: ratio of max cluster size to average cluster size.

    Args:
        network: the network object containing nodes and cluster info

    Returns:
        y7 (float): Load imbalance metric (higher means worse load balancing)
    """
    ch_nodes = network.cluster_heads()
    R = len(ch_nodes)
    if R == 0:
        return 1  # worst-case imbalance when no CHs exist

    cluster_sizes = []

    for ch in ch_nodes:
        members = [node for node in network.nodes 
                   if node.is_alive and not node.is_ch and node.cluster_id == ch.id]
        cluster_size = len(members)
        cluster_sizes.append(cluster_size)

    max_size = max(cluster_sizes) if cluster_sizes else 1
    avg_size = sum(cluster_sizes) / R if R > 0 else 1

    return max_size / avg_size if avg_size > 0 else 1
