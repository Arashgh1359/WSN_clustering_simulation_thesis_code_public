# File: clustering/LEACH.py

import random
from config import Config
from .base import BaseClustering

class LEACH(BaseClustering):
    """LEACH (Low Energy Adaptive Clustering Hierarchy) clustering protocol."""

    def __init__(self, network):
        super().__init__(network)
        self.name = "LEACH"
        self.rounds_with_no_ch = 0  # Tracks consecutive rounds without CHs

    def setup_phase(self):
        """
        Main setup phase of each round:
        1. Elect cluster heads (CHs) using LEACH rules with epoch control
        2. Form clusters by assigning nodes to CHs
        3. If no CHs selected, fallback with relaxed constraints
        """
        self.network.reset_round()  # Reset per-round node parameters

        # Step 1: Standard LEACH cluster head election
        self._elect_cluster_heads()

        # Step 2: Cluster formation
        self._form_clusters()

        # Step 3: If no CHs were selected, attempt relaxed fallback election
        if not self.network.cluster_heads():
            self.rounds_with_no_ch += 1

            # Increase probability slightly for fallback election, but cap it
            p_relaxed = min(Config.P * (1 + self.rounds_with_no_ch * 0.025), 0.15)

            # Perform relaxed CH election with cap
            self._elect_cluster_heads_relaxed(p_relaxed)
            self._form_clusters()
        else:
            self.rounds_with_no_ch = 0  # Reset counter if CHs were selected

    def _elect_cluster_heads(self, p=None):
        """
        Elect CHs using LEACH's epoch-based threshold control.
        Caps the number of CHs to avoid large variations.
        """
        if p is None:
            p = Config.P

        current_round = self.network.round
        epoch = int(1 / p)

        eligible_nodes = []

        # Select eligible nodes that haven't been CHs in the last epoch
        for node in self.network.alive_nodes():
            if (current_round - node.last_ch_round) >= epoch:
                # Calculate LEACH threshold T(n)
                T = p / (1 - p * (current_round % epoch)) if (current_round % epoch) != 0 else p
                if random.random() < T:
                    eligible_nodes.append(node)

        # Cap CH count to 10% of alive nodes
        # max_chs = int(0.10 * len(self.network.alive_nodes()))
        max_chs = max(1, int(0.10 * len(self.network.alive_nodes())))
        selected_nodes = random.sample(eligible_nodes, min(len(eligible_nodes), max_chs))

        for node in selected_nodes:
            node.is_ch = True
            node.cluster_id = node.id
            node.last_ch_round = current_round

    def _elect_cluster_heads_relaxed(self, p):
        """
        Fallback CH election method:
        - No epoch restriction
        - Still limits number of CHs to avoid spikes
        """
        eligible_nodes = [node for node in self.network.alive_nodes() if random.random() < p]

        # Cap the number of CHs
        # max_chs = int(0.10 * len(self.network.alive_nodes()))
        max_chs = max(1, int(0.10 * len(self.network.alive_nodes())))
        selected_nodes = random.sample(eligible_nodes, min(len(eligible_nodes), max_chs))

        for node in selected_nodes:
            node.is_ch = True
            node.cluster_id = node.id
            node.last_ch_round = self.network.round

    def _form_clusters(self):
        """
        Assign each alive non-CH node to the nearest CH.
        If no CHs exist, all nodes are left to communicate directly with the BS.
        """
        cluster_heads = self.network.cluster_heads()

        # No CHs → nodes will talk directly to base station
        if not cluster_heads:
            for node in self.network.alive_nodes():
                node.cluster_id = -1
            return

        # Assign each non-CH node to its nearest CH
        for node in self.network.alive_nodes():
            if node.is_ch:
                continue  # Skip CHs

            nearest_ch = None
            min_distance = float('inf')

            for ch in cluster_heads:
                distance = node.distance_to(ch)
                if distance < min_distance:
                    min_distance = distance
                    nearest_ch = ch

            if nearest_ch:
                node.cluster_id = nearest_ch.id
            else:
                node.cluster_id = -1  # Fallback: communicate directly with BS