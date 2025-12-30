# File: fitness/y1_optimal_cluster_ratio.py

from config import Config, FITNESS_PENALTY, ALPHA

def y1_optimal_cluster_ratio(k, ch_candidate_count, alive_count):
    """
    y₁ = α * |k - k_opt| / S

    Soft symmetric penalty for deviation from the ideal number of CHs.

    Parameters:
        k (int): Actual number of CHs
        ch_candidate_count (int): CH-eligible nodes (S)

    Returns:
        float: y1 penalty
    """
    if ch_candidate_count == 0 or alive_count == 0:
        return FITNESS_PENALTY

    # Ideal number of CHs based on candidate pool
    k_opt = max(1, int(Config.P * alive_count))

    # Symmetric deviation penalty, scaled by α
    return ALPHA * abs(k - k_opt) / ch_candidate_count
