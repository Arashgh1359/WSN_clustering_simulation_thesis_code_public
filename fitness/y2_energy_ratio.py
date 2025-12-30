# File: fitness/y2_energy_ratio.py

"""
Normalized y₂ = 1 - (Sum of energy of CHs / Sum of energy of all nodes)

This version returns a value in [0, 1], where:
    - 0 → Perfect: all CHs contain all the energy (ideal but unlikely)
    - ~1 → Bad: CHs have little energy compared to others (bad CH selection)
"""

def y2_energy_ratio(node_energies, ch_indices):
    """
    Parameters:
        node_energies (List[float]): Energies of all nodes
        ch_indices (List[int]): Indices of cluster head nodes

    Returns:
        float: Normalized y₂ in range [0, 1]
    """
    total_energy_all_nodes = sum(node_energies)
    if not ch_indices or total_energy_all_nodes == 0:
        return 1.0  # Worst case

    total_energy_chs = sum(node_energies[i] for i in ch_indices)

    # Normalize as 1 - (CH energy / total energy)
    ratio = total_energy_chs / total_energy_all_nodes
    return 1.0 - ratio