# File: network.py
"""
Network class for Wireless Sensor Network (WSN) simulation.
"""
import random
import numpy as np
from node import Node
from config import Config

class Network:
    """
    Network class representing a full WSN deployment.
    Responsibilities:
    - node placement
    - round-by-round reset
    - global counters for energy, lifetime, delay, throughput
    - interface used by clustering algorithms (PSO, GWO, WOA, WGWO)
    """

    def __init__(self, seed=None):
        """Initialize network with random node positions."""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            
        self.nodes = []
        self.bs = Config.BS_POSITION  # Base station position
        self.round = 0

        # --- delay & throughput counters used by node.py ---
        self.successful_transmissions = 0   # per-round count of successful transmits (optional)
        self.total_delay = 0.0              # legacy/optional: sum of hop delays (kept for compatibility)
        self.total_e2e_delay = 0.0          # sum of end-to-end delays for packets delivered to BS
        self.delivered_packets = 0          # number of original packets delivered to BS

        self.create_network()
        
    # ------------------------------------------------------------
    def create_network(self):
        """Create nodes with random positions in the network area."""
        self.nodes = []
        for i in range(Config.NUM_NODES):
            x = random.uniform(0, Config.NETWORK_SIZE)
            y = random.uniform(0, Config.NETWORK_SIZE)
            node = Node(i, x, y)
            node.network = self  # Instance-level reference to the network
            # ensure node has incoming_packets and aggregated_data_size attributes
            node.incoming_packets = []
            node.aggregated_data_size = None
            self.nodes.append(node)
    
    # ------------------------------------------------------------
    def reset_round(self):
        """
        Reset full node state before each round.
        Called by clustering algorithms at the start of round t.
        """
        for node in self.nodes:
            node.reset_round_params()
            
        # Reset per-round network counters
        self.successful_transmissions = 0  #Reset successful packet counter at each round
        self.total_delay = 0.0  # Reset delay accumulator for each round
        # Reset the E2E accounting counters as well
        self.total_e2e_delay = 0.0
        self.delivered_packets = 0

    # ------------------------------------------------------------
    def reset_round_state(self):
        """
        A lighter reset used only by some algorithms (e.g., PSO position update).
        Reset only the per-round clustering flags (is_ch, cluster_id),
        without touching node.energy or round history.
        """
        # print(f"[DEBUG network.reset_round] called. round before reset = {self.round}")

        for node in self.nodes:
            node.is_ch = False
            node.cluster_id = None

        # print(f"[DEBUG network.reset_round] done. delivered_packets={self.delivered_packets}, total_e2e_delay={self.total_e2e_delay}")

    # ------------------------------------------------------------
    # Convenience getters
    # ------------------------------------------------------------
    def alive_nodes(self):
        """Return list of alive nodes."""
        return [node for node in self.nodes if node.is_alive]
    
    def dead_nodes(self):
        """Return list of dead nodes."""
        return [node for node in self.nodes if not node.is_alive]
    
    def cluster_heads(self):
        """Return list of cluster head nodes."""
        return [node for node in self.nodes if node.is_alive and node.is_ch]
    
    def total_energy(self):
        """Calculate total remaining energy in the network."""
        return sum(node.energy for node in self.nodes)
    
    def avg_energy(self):
        """Calculate average energy of alive nodes."""
        alive = self.alive_nodes()
        if not alive:
            return 0
        return sum(node.energy for node in alive) / len(alive)
    
    def round_energy_consumption(self):
        """Calculate total energy consumed in current round."""
        return sum(node.round_energy_consumed for node in self.nodes)
    
    def is_network_alive(self):
        """Check if network is still operational (has alive nodes)."""
        return len(self.alive_nodes()) > 0
    
    # ------------------------------------------------------------
    # Lifetime statistics
    # ------------------------------------------------------------
    def get_node_death_statistics(self):
        """Get information about node deaths for FND, HND, LND metrics."""
        alive_count = len(self.alive_nodes())
        dead_count = len(self.dead_nodes())
        total_nodes = Config.NUM_NODES
        
        FND_count = int(Config.FND_THRESHOLD * total_nodes)
        HND_count = int(Config.HND_THRESHOLD * total_nodes)
        LND_count = int(Config.LND_THRESHOLD * total_nodes)
        
        return {
            "alive": alive_count,
            "dead": dead_count,
            "FND_reached": dead_count >= FND_count,
            "HND_reached": dead_count >= HND_count,
            "LND_reached": dead_count >= LND_count
        }

    # ------------------------------------------------------------
    # Clustering interface
    # ------------------------------------------------------------
    def update_clustering(self, clustering_position):
        """
        Update the clustering configuration of the network based on a given clustering position.
        The clustering_position represents which cluster each node belongs to.
        """
        for i, node in enumerate(self.nodes):
            node.cluster_id = clustering_position[i]  # Assign the cluster id from the particle's position
    # ------------------------------------------------------------
    # Manual node insertion (required for fixed-topology tests)
    # ------------------------------------------------------------
    def add_node(self, node):
        """Add a manually created node to the network."""
        node.network = self      # لینک نود به شبکه
        node.incoming_packets = []
        node.aggregated_data_size = None
        self.nodes.append(node)
