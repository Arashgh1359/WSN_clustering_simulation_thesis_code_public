# File: fitness/y6_inter_cluster_distance.py
"""
y6: Inter-cluster spacing metric (lower is better)

Purpose
-------
This metric evaluates how well the cluster heads (CHs) are spatially separated.
It penalizes configurations where CHs are too close to each other.

Revised Definition (Requested)
------------------------------
We normalize CH spacing using:

    y6 = D_th / AvgNearest

Where:
    - D_th = Expected spacing between CHs in a well-distributed grid.
             D_th = area_length / sqrt(R)

    - AvgNearest = For each CH, the distance to its nearest other CH,
                   averaged over all CHs.

Interpretation
--------------
If the CHs are properly spread:
    AvgNearest ≈ D_th  →  y6 ≈ 1  (good)

If CHs are clumped or fall too close:
    AvgNearest << D_th → y6 >> 1  (penalty)

This version is more stable and gives a clear scale for normalization.
"""

import numpy as np
from config import FITNESS_PENALTY


def y6_inter_cluster_distance(cluster_heads, area_length=100):
    """
    Compute the inter-cluster spacing metric y6.

    Parameters
    ----------
    cluster_heads : List[(float, float)]
        Coordinates of cluster heads (CHs).
    area_length : float
        Side length of the square monitoring field.

    Returns
    -------
    float
        y6 metric value. Lower is better.
        If invalid or degenerate, returns FITNESS_PENALTY.
    """

    # Number of cluster heads
    R = len(cluster_heads)

    # A valid y6 requires at least 2 CHs
    if R < 2:
        return FITNESS_PENALTY

    # Convert CH list to numpy array for vector operations
    positions = np.array(cluster_heads)

    # --------------------------------------------------------
    # Numerator (Num): Expected spacing in ideal grid layout
    # --------------------------------------------------------
    # For R CHs uniformly distributed in a square field,
    # the expected spacing is approximately:
    #
    #     D_th = L / sqrt(R)
    #
    D_th = area_length / np.sqrt(R)
    num = D_th  # As requested: numerator always uses D_th

    # --------------------------------------------------------
    # Denominator (Den): Average nearest-neighbor distance
    # --------------------------------------------------------
    nearest = []
    for i in range(R):
        # Distance of CH_i to all other CHs
        ds = [
            np.linalg.norm(positions[i] - positions[j])
            for j in range(R) if j != i
        ]

        # Pick the nearest CH to CH_i
        if ds:
            nearest.append(min(ds))

    # Mean nearest-neighbor distance
    den = np.mean(nearest) if nearest else 0

    # Avoid division by zero or degenerate cases
    if den == 0:
        return FITNESS_PENALTY

    # Final metric
    return num / den
