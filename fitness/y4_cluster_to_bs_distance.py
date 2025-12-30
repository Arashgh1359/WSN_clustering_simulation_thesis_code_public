from typing import List, Tuple
import numpy as np
from config import FITNESS_PENALTY


def y4_cluster_to_bs_distance(
    cluster_heads: List[Tuple[float, float]],
    base_station_pos: Tuple[float, float],
    area_length: float,
) -> float:
    """
    y4: average CH-to-BS distance, normalized by max possible distance.

    Formula
    -------
        y4 = (avg_{CH} distance(CH, BS)) / d_max

    where:
        d_max = max distance between BS and the field corners.

    This ensures normalization works for BS inside or outside the field.

    Parameters
    ----------
    cluster_heads : List[Tuple[float, float]]
        Coordinates of all cluster-heads.
    base_station_pos : Tuple[float, float]
        Coordinates of the base station.
    area_length : float
        Length of the square field.

    Returns
    -------
    float
        Normalized average CH-to-BS distance in [0, 1] (lower is better).
        Returns FITNESS_PENALTY if no CHs exist or invalid area_length.
    """
    R = len(cluster_heads)
    if R == 0 or area_length <= 0.0:
        return float(FITNESS_PENALTY)

    bs = np.array(base_station_pos)

    # 1) compute max possible distance (BS to farthest corner)
    corners = np.array([
        [0.0, 0.0],
        [0.0, area_length],
        [area_length, 0.0],
        [area_length, area_length],
    ])
    d_max = np.max([np.linalg.norm(bs - c) for c in corners])
    if d_max <= 0.0:
        return float(FITNESS_PENALTY)

    # 2) compute average distance of CHs to BS
    distances = [float(np.linalg.norm(np.array(ch) - bs)) for ch in cluster_heads]
    avg_distance = np.mean(distances)

    return float(avg_distance / d_max)
