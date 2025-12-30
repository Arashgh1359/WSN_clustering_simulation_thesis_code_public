# File: metrics.py
"""
Clean and corrected Metrics module for WSN simulation.
Fully based on ACTUAL transmission results:
- network.successful_transmissions
- network.total_delay
- CH.aggregated_data_size (real aggregated bits)
"""

import numpy as np
from config import Config


class MetricsCollector:
    def __init__(self, network):
        self.network = network

        self.metrics = {
            "rounds": [],
            "alive_nodes": [],
            "dead_nodes": [],
            "total_energy": [],
            "energy_consumed": [],
            "packet_delivery_ratio": [],
            "throughput": [],
            "end_to_end_delay": [],
            "cluster_count": [],
            "FND_round": None,
            "HND_round": None,
            "LND_round": None,
        }

        # cumulative
        self.packets_sent = 0
        self.packets_received = 0
        self.total_delay = 0

    # -------------------------------------------------------------
    def collect_round_metrics(self):
        """Collect all metrics for current round."""

        # print(f"[DEBUG metrics] round={self.network.round} network.delivered_packets={getattr(self.network,'delivered_packets',0)} total_e2e_delay={getattr(self.network,'total_e2e_delay',0.0)}")
        # for ch in self.network.cluster_heads():
        #     print(f"  METR CH {ch.id}: ch.delivered_packets={getattr(ch,'delivered_packets',0)}, aggregated_bits={getattr(ch,'aggregated_data_size',None)}")

        round_num = self.network.round
        alive = len(self.network.alive_nodes())
        dead = len(self.network.dead_nodes())
        cluster_count = len(self.network.cluster_heads())

        self.metrics["rounds"].append(round_num)
        self.metrics["alive_nodes"].append(alive)
        self.metrics["dead_nodes"].append(dead)
        self.metrics["cluster_count"].append(cluster_count)
        self.metrics["total_energy"].append(self.network.total_energy())
        self.metrics["energy_consumed"].append(self.network.round_energy_consumption())

        # update FND/HND/LND
        death_stats = self.network.get_node_death_statistics()
        if death_stats["FND_reached"] and self.metrics["FND_round"] is None:
            self.metrics["FND_round"] = round_num
        if death_stats["HND_reached"] and self.metrics["HND_round"] is None:
            self.metrics["HND_round"] = round_num
        if death_stats["LND_reached"] and self.metrics["LND_round"] is None:
            self.metrics["LND_round"] = round_num

        # compute packet metrics
        self._calculate_packet_metrics(alive)

    # -------------------------------------------------------------
    def _calculate_packet_metrics(self, alive_count):
        """Compute PDR, throughput, and delay based on actual delivered packets.
        Robust for both clustered (CH forwards) and direct-transmission cases.
        """

        # 1) If no alive nodes → no traffic
        if alive_count == 0:
            self.metrics["packet_delivery_ratio"].append(0)
            self.metrics["throughput"].append(0)
            self.metrics["end_to_end_delay"].append(0)
            return

        # ----------------------------------------------------
        # PACKET DELIVERY (delivered original packets)
        # Sum per-CH delivered packets first (preferred, more granular)
        ch_delivered_sum = 0
        for ch in self.network.cluster_heads():
            ch_delivered_sum += getattr(ch, "delivered_packets", 0)

        # Network-level delivered packets (fallback / includes direct SN->BS)
        network_delivered = getattr(self.network, "delivered_packets", 0)

        # If per-CH sum is zero (e.g., direct-transmission case), use network counter
        packets_delivered_this_round = ch_delivered_sum if ch_delivered_sum > 0 else network_delivered

        # Update cumulative sent/received counts for PDR
        packets_sent_this_round = alive_count
        self.packets_sent += packets_sent_this_round
        self.packets_received += packets_delivered_this_round

        pdr = self.packets_received / max(1, self.packets_sent)
        self.metrics["packet_delivery_ratio"].append(pdr)

        # ----------------------------------------------------
        # THROUGHPUT (bits delivered to BS)
        # Sum aggregated bits sent by CHs (these are what CHs actually sent)
        aggregated_bits_sum = 0
        ch_delivered_bits_sum = 0
        for ch in self.network.cluster_heads():
            if getattr(ch, "aggregated_data_size", None) is not None:
                aggregated_bits_sum += ch.aggregated_data_size
            # also compute how many original packets CH forwarded (for accounting)
            ch_delivered_bits_sum += getattr(ch, "delivered_packets", 0)

        # Direct-delivered original packets (delivered by nodes directly to BS)
        # = total network_delivered - sum_delivered_by_CHs
        direct_delivered = max(0, network_delivered - ch_delivered_sum)

        # Bits delivered by direct senders
        direct_bits = direct_delivered * Config.PACKET_SIZE

        # Total throughput bits delivered to BS this round
        throughput_bits = aggregated_bits_sum + direct_bits

        self.metrics["throughput"].append(throughput_bits)

        # ----------------------------------------------------
        # END-TO-END DELAY
        total_e2e = getattr(self.network, "total_e2e_delay", 0.0)
        if packets_delivered_this_round > 0:
            delay = total_e2e / packets_delivered_this_round
        else:
            delay = 0

        self.total_delay += total_e2e
        self.metrics["end_to_end_delay"].append(delay)

        # ----------------------------------------------------
        # Reset network & per-CH counters for next round
        # (keep cumulative self.packets_sent / self.packets_received across rounds)
        self.network.total_e2e_delay = 0.0
        self.network.delivered_packets = 0
        for ch in self.network.cluster_heads():
            ch.delivered_packets = 0

    # # -------------------------------------------------------------
    def get_final_metrics(self):
        """Return summary metrics of entire simulation."""
        if not self.metrics["rounds"]:
            return None

        return {
            "network_lifetime": len(self.metrics["rounds"]),
            "FND_round": self.metrics["FND_round"],
            "HND_round": self.metrics["HND_round"],
            "LND_round": self.metrics["LND_round"],
            "avg_throughput": np.mean(self.metrics["throughput"]) if self.metrics["throughput"] else 0,
            "avg_delay": np.mean(self.metrics["end_to_end_delay"]) if self.metrics["end_to_end_delay"] else 0,
            "avg_pdr": np.mean(self.metrics["packet_delivery_ratio"]) if self.metrics["packet_delivery_ratio"] else 0,
        }

    # -------------------------------------------------------------
    def get_all_metrics(self):
        return self.metrics
