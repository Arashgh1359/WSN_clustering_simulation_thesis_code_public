# File: config.py
"""
Configuration module for WSN simulation.
Contains parameters for network setup, energy model, and simulation settings.
"""
# === Fitness Weights Configuration ===
import numpy as np

# Raw weights for each subfunction y1 to y7 (changeable)
RAW_FITNESS_WEIGHTS = np.array([1, 1, 1, 1, 1, 1, 1])

# Normalized weights such that sum = 1
NORMALIZED_FITNESS_WEIGHTS = RAW_FITNESS_WEIGHTS / RAW_FITNESS_WEIGHTS.sum()

# A large finite value to substitute for "infinite" cost
FITNESS_PENALTY = 1e6


# y1 Symmetric deviation penalty
# You can adjust this constant as needed (e.g., 5–15 based on experiments)
ALPHA = 10

def print_fitness_weights():
    """
    Print fitness function weights with labels and sum check.
    """
    labels = [
        "y1 (CH ratio)",
        "y2 (Energy ratio)",
        "y3 (Intra-cluster quality)",
        "y4 (CH-to-BS distance)",
        "y5 (Intra distance)",
        "y6 (Inter distance)",
        "y7 (Load imbalance)"
    ]
    print("\n📊 Fitness Weights:")
    for label, w in zip(labels, NORMALIZED_FITNESS_WEIGHTS):
        print(f"{label:<30} = {w:.3f}")
    print(f"{'Total':<30} = {sum(NORMALIZED_FITNESS_WEIGHTS):.3f}")
    print("-" * 40)

class Config:
    # Network parameters
    NETWORK_SIZE = 100  # meters x meters
    NUM_NODES = 100
    BS_POSITION = (50, 150)  # Base station position (x, y)
    # BS_POSITION = (50, 50)  # Base station position (x, y)
    DATA_RATE = 250000

    # Energy model parameters
    INITIAL_ENERGY = 0.5  # Joules
    E_ELEC = 50e-9  # Energy for running the radio electronics (J/bit)
    E_FS = 10e-12  # Free space model for transmitter amplifier (J/bit/m^2)
    E_MP = 0.0013e-12  # Multi-path model for transmitter amplifier (J/bit/m^4)
    D_THRESHOLD = 87  # Distance threshold for energy model switching (m)
    E_DA = 5e-9  # Data aggregation energy (J/bit)
    
    # Packet parameters
    PACKET_SIZE = 4000  # bits
    CH_PACKET_SIZE = 6000  # bits (for cluster heads after aggregation)
    HEADER_SIZE = 200  # bits
    CONTROL_PACKET_SIZE = 200  # bits for control packets
    DATA_AGGREGATION_RATE = 1

    # Simulation parameters
    NUM_SIMULATIONS = 10  # Number of different random topologies to simulate
    MAX_ROUNDS = 9999  # Maximum number of rounds (simulation will stop if all nodes die)
    
    # LEACH parameters
    P = 0.05  # Percentage of nodes that will be cluster heads

    # Performance thresholds
    FND_THRESHOLD = 0.01  # First node death (1% of nodes)
    HND_THRESHOLD = 0.5   # Half nodes death (50% of nodes)
    LND_THRESHOLD = 0.99  # Last node death (99% of nodes)
