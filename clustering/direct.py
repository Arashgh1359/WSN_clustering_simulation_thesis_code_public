# File: clustering/direct.py

from .base import BaseClustering

class NoClustering(BaseClustering):
    """Direct Transmission - No Clustering."""

    def __init__(self, network):
        super().__init__(network)
        self.name = "Direct"

    def setup_phase(self):
        """No clustering, just reset cluster info."""
        self.network.reset_round()
        # Mark all nodes as regular (no CHs)
        for node in self.network.alive_nodes():
            node.is_ch = False
            node.cluster_id = -1

    def steady_phase(self):
        """Each alive node sends directly to the base station and delay is calculated."""
        from config import Config
        signal_speed = 3e8  # m/s (speed of light)

        for node in self.network.alive_nodes():
            # Skip if node is dead
            if not node.is_alive:
                continue

            # Calculate distance to base station
            distance_to_bs = node.distance_to(self.network.bs)

            # Transmit packet
            success = node.transmit_to(self.network.bs, Config.PACKET_SIZE)

            # Compute delay even if packet is lost (for fairness)
            tx_delay = Config.PACKET_SIZE / 250000  # 250 kbps
            prop_delay = distance_to_bs / signal_speed
            delay = tx_delay + prop_delay

            # Add delay to network's total delay
            self.network.total_delay += delay

            # Optionally count successful delivery
            if success:
                self.network.successful_transmissions += 1