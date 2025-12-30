# File: clustering/base.py

from config import Config
from node import Node

class BaseClustering:
    """Base class for clustering algorithms."""
    
    def __init__(self, network):
        self.network = network
        self.name = "Base"
    
    def setup_phase(self):
        """Select cluster heads and form clusters."""
        pass
    
    def steady_phase(self):
        """Handle data transmission within clusters and to base station."""
        # Step 1: Nodes send data to their cluster heads
        self._nodes_to_ch_transmission()
        
        # Step 2: Cluster heads aggregate data
        self._ch_data_aggregation()
        
        # Step 3: Cluster heads send aggregated data to BS
        self._ch_to_bs_transmission()

        # print(f"[DEBUG steady] round={self.network.round} total_e2e_delay={self.network.total_e2e_delay} delivered_packets={self.network.delivered_packets}")
        # for ch in self.network.cluster_heads():
        #     print(f"  CH {ch.id}: aggregated_bits={getattr(ch,'aggregated_data_size',None)}, ch.delivered_packets={getattr(ch,'delivered_packets',0)}, incoming_count={len(getattr(ch,'incoming_packets',[]))}")
    
    def _nodes_to_ch_transmission(self):
        """Nodes send data to their cluster heads or directly to BS.

        Important: we always charge RX energy on the receiver (if it's a Node) regardless
        of whether the reception was successful to model radio-on consumption.
        """
        for node in self.network.nodes:
            if not node.is_alive or node.is_ch:
                continue

            # Find the node's cluster head
            cluster_head = None
            for ch in self.network.cluster_heads():
                if ch.id == node.cluster_id:
                    cluster_head = ch
                    break

            # Determine receiver
            if cluster_head:
                receiver = cluster_head
            else:
                receiver = self.network.bs

            # Transmit packet (Node.transmit_to handles hop delay and network accounting)
            success = node.transmit_to(receiver, Config.PACKET_SIZE)

            # Charge RX energy for the receiver regardless of success (models radio-on energy)
            if isinstance(receiver, Node):
                # receiver.receive will deduct RX energy; it returns False if node dies while receiving
                receiver.receive(Config.PACKET_SIZE)

    def _ch_data_aggregation(self):
        """Cluster heads aggregate data from their cluster members.

        Energy for aggregation is charged based on number of *attempts* (radio-on for each incoming),
        but aggregated output size is computed from number of *successful* receipts.
        """
        for ch in self.network.cluster_heads():
            # incoming_packets contains records with {"origin", "acc_delay", "success"}
            member_attempts = getattr(ch, "incoming_packets", [])
            received_member_count_attempts = len(member_attempts)
            received_member_count_success = sum(1 for pkt in member_attempts if pkt.get("success"))

            # CH's own packet counts as an attempt and a success if CH is alive
            own_packet = 1 if ch.is_alive else 0
            num_attempts = received_member_count_attempts + own_packet
            num_successful = received_member_count_success + own_packet

            # bookkeeping for metrics
            ch.aggregated_count_attempts = num_attempts
            ch.aggregated_count_success = num_successful

            # Charge aggregation energy based on attempts
            # Use existing aggregate_data to consume energy (it expects num_packets)
            # but after this call we will overwrite aggregated_data_size to reflect successful count.
            _ = ch.aggregate_data(num_attempts)

            # Now compute aggregated_data_size based on successful packets only
            agg_frac = max(0.0, 1.0 - getattr(Config, "DATA_AGGREGATION_RATE", 0.0))
            ch.aggregated_data_size = num_successful * Config.PACKET_SIZE * agg_frac

            # --- 🔥 Ensure minimum output size = one full packet ---
            ch.aggregated_data_size = max(Config.CH_PACKET_SIZE, ch.aggregated_data_size)

    def _ch_to_bs_transmission(self):
        """Cluster heads send aggregated data to base station."""
        for ch in self.network.cluster_heads():
            # determine size to transmit (use aggregated size if computed)
            data_size = getattr(ch, "aggregated_data_size", None)
            if data_size is None or data_size <= 0:
                # fallback: if we know how many original packets to forward, estimate aggregated size
                agg_count = getattr(ch, "aggregated_count", None)
                if agg_count is not None:
                    data_size = agg_count * Config.PACKET_SIZE * (1 - getattr(Config, "DATA_AGGREGATION_RATE", 0.0))
                else:
                    # last resort: use default CH_PACKET_SIZE
                    data_size = Config.CH_PACKET_SIZE

            # Transmit aggregated data to base station
            ch.transmit_to(self.network.bs, data_size)
            # Note: Node.transmit_to will handle updating network.total_e2e_delay and network.delivered_packets
            # for each original packet (using ch.incoming_packets buffer).

    def _form_clusters(self, dry_run: bool = False):
        """Assign each node to the nearest cluster head."""
        chs = self.network.cluster_heads()
        for node in self.network.alive_nodes():
            if node.is_ch:
                continue
            nearest_ch = min(chs, key=lambda ch: node.distance_to(ch), default=None)
            if nearest_ch and not dry_run:
                node.cluster_id = nearest_ch.id