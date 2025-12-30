# File: node.py
"""
Node class for Wireless Sensor Network (WSN) simulation.
"""
import random
import math
from config import Config

class Node:
    """
    Each sensor node has:
    - physical properties (position, distance, radio model)
    - battery/energy model
    - role in clustering (CH/member)
    - packet buffer for multi‑hop delay accounting
    - support for data aggregation
    - support for end‑to‑end delay calculation for SN→CH→BS path
    """

    def __init__(self, id, x, y):
        self.id = id
        self.x = x
        self.y = y

        # --- energy model ---
        self.energy = Config.INITIAL_ENERGY
        self.is_alive = True

        # --- clustering role ---
        self.is_ch = False  # Cluster head status
        self.cluster_id = -1  # ID of the cluster it belongs to (-1 = no cluster)
        self.last_ch_round = -1  # used by LEACH‑type rotation

        # --- data & buffer ---
        self.data = Config.PACKET_SIZE  # Data to transmit
        self.round_energy_consumed = 0  # Energy consumed in current round

        # For storing SN→CH delay stamps
        self.incoming_packets = []  # list of {"origin":id, "acc_delay":float}

        # number of original packets this node (as CH) has forwarded to BS in current round
        self.delivered_packets = 0
        
        # aggregated packet size after data aggregation step (in bits)
        self.aggregated_data_size = None

        # reference to Network instance
        self.network = None

    # ------------------------------------------------------------
    # Distance model
    # ------------------------------------------------------------
    def distance_to(self, other):
        """Euclidean distance: supports Node or (x,y) tuple (e.g., BS)."""
        if isinstance(other, Node):
            return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
        else:  # Assuming other is a tuple (x, y)
            return math.sqrt((self.x - other[0])**2 + (self.y - other[1])**2)

    # ------------------------------------------------------------
    # Radio energy model (LEACH-like): Tx, Rx, Aggregation
    # ------------------------------------------------------------
    def transmit_energy(self, bits, distance):
        """Energy consumption for transmitting a packet of size 'bits'."""
        if distance < Config.D_THRESHOLD:
            return bits * (Config.E_ELEC + Config.E_FS * distance**2)
        else:
            return bits * (Config.E_ELEC + Config.E_MP * distance**4)

    def receive_energy(self, bits):
        """Energy to receive a packet of size 'bits'."""
        return bits * Config.E_ELEC

    def aggregate_energy(self, bits):
        """Energy consumption for data aggregation on 'bits' total input."""
        return bits * Config.E_DA

    # ------------------------------------------------------------
    # Energy bookkeeping
    # ------------------------------------------------------------
    def consume_energy(self, amount):
        """Reduce node energy and update alive status."""
        self.energy -= amount
        if self.energy <= 0:
            self.energy = 0
            self.is_alive = False

    # ------------------------------------------------------------
    # Transmit method
    # ------------------------------------------------------------
    def transmit_to(self, receiver, packet_size):
        """
        Unified transmit operation for a WSN node.
        Supports:
        - SN → CH
        - CH → BS

        Behavior:
        - Damage: energy for TX is always consumed when calling this function.
        - The function records an attempt in the receiver buffer for SN->CH with a 'success' flag.
        - CH->BS forwarding increments network.delivered_packets and total_e2e_delay
          ONLY for original packets that were successfully received at CH (success==True)
          and only if the CH->BS hop itself succeeds.
        - The function returns a boolean 'did_succeed' for this hop.
        """
        # 1. Verify node is alive before transmitting
        if not self.is_alive:
            return False

        # 2. Calculate transmission distance (meters)
        distance = self.distance_to(receiver)

        # 3. Compute energy cost for transmission (joules)
        energy_cost = self.transmit_energy(packet_size, distance)

        # 4. Deduct energy cost from node's battery
        self.consume_energy(energy_cost)

        # 5. Determine success probability based on distance (exponential decay)
        #    Psucc = exp(-alpha * d)
        #    where alpha is path‑loss factor in [1/m]
        alpha = 0.01
        success_probability = math.exp(-alpha * distance)
        success_probability = max(0.0, min(success_probability, 1.0))
        # for test
        # success_probability = 1

        # Decide whether this hop succeeded
        did_succeed = self.is_alive and (random.random() < success_probability)

        # Network bookkeeping (if available)
        if hasattr(self, "network") and self.network is not None:
            # Hop delay
            data_rate = getattr(Config, "DATA_RATE", 250000)  # bits/sec
            tx_delay = packet_size / data_rate
            prop_delay = distance / 3e8
            hop_delay = tx_delay + prop_delay

            # Case: SN -> CH (receiver is Node)
            if isinstance(receiver, Node):
                # Record attempt in receiver buffer with success flag and hop delay
                receiver.incoming_packets.append({
                    "origin": self.id,
                    "acc_delay": hop_delay,
                    "success": did_succeed
                })

                # Legacy/optional counter for successful transmissions
                if did_succeed:
                    self.network.successful_transmissions += 1

                # NOTE: Do NOT call receiver.receive() here. BaseClustering will call receiver.receive()
                # unconditionally to model RX energy (radio-on) for each attempt.

            # Case: CH -> BS (receiver is BS tuple)
            else:
                # Only if CH->BS hop succeeded, we forward successful originals
                if did_succeed:
                    if self.incoming_packets:
                        # forward only member packets that were successfully received earlier at CH
                        successful_members = [pkt for pkt in self.incoming_packets if pkt.get("success")]
                        num_forwarded = len(successful_members) + 1  # +1 for CH's own packet

                        # accumulate E2E delay and delivered packet count for each successful original
                        for pkt in successful_members:
                            self.network.total_e2e_delay += (pkt["acc_delay"] + hop_delay)
                            self.network.delivered_packets += 1

                        # CH's own packet
                        self.network.total_e2e_delay += hop_delay
                        self.network.delivered_packets += 1

                        # update CH-level delivered count
                        self.delivered_packets = getattr(self, "delivered_packets", 0) + num_forwarded

                        # clear buffer after forwarding
                        self.incoming_packets = []

                    else:
                        # CH had no member attempts — forward its own packet
                        self.network.total_e2e_delay += hop_delay
                        self.network.delivered_packets += 1
                        self.delivered_packets = getattr(self, "delivered_packets", 0) + 1

                else:
                    # CH->BS failed: do NOT increment delivered counters or total_e2e_delay.
                    # Note: TX energy already consumed above; incoming_packets remain for CH.
                    pass

        return did_succeed


    # ------------------------------------------------------------
    # Receive method
    # ------------------------------------------------------------
    def receive(self, bits):
        """Consume energy for receiving 'bits' worth of data."""
        if not self.is_alive:
            return False

        energy_consumed = self.receive_energy(bits)

        if energy_consumed > self.energy:
            self.energy = 0
            self.is_alive = False
            return False

        self.energy -= energy_consumed
        self.round_energy_consumed += energy_consumed

        if self.energy <= 0:
            self.is_alive = False
            self.energy = 0

        return True

    # ------------------------------------------------------------
    # Data aggregation model (CH only)
    # ------------------------------------------------------------
    def aggregate_data(self, num_packets):
        """
        Aggregate data arriving at the cluster head.
        Applies:
        - energy cost for aggregation
        - data compression via DATA_AGGREGATION_RATE
        Returns:
        - aggregated data size in bits (0 if failed)
        """
        # 1) Preconditions
        if not self.is_alive or not self.is_ch:
            return 0
        # 2) Total incoming bits (including CH's own packet)
        total_bits = num_packets * Config.PACKET_SIZE
        # 3) Compute energy cost for aggregation (joules)        
        energy_consumed = self.aggregate_energy(total_bits)
        # 4) If not enough energy to perform aggregation, the node dies; aggregation fails
        if energy_consumed > self.energy:
            self.energy = 0
            self.is_alive = False
            return 0
        # 5) Deduct aggregation energy cost and update round consumption
        self.energy -= energy_consumed
        self.round_energy_consumed += energy_consumed
        # Safety: if energy exhausted after deduction, mark dead
        if self.energy <= 0:
            self.energy = 0
            self.is_alive = False
        # 6) Apply data aggregation rate: fraction of bits that remain after aggregation
        agg_frac = max(0.0, 1.0 - getattr(Config, "DATA_AGGREGATION_RATE", 0.0))
        aggregated_bits = total_bits * agg_frac
        # 7) Store aggregated data size in node for later use in transmission
        self.aggregated_data_size = aggregated_bits
        # 8) Return aggregated size (bits)
        return aggregated_bits

    # ------------------------------------------------------------
    # Per‑round reset
    # ------------------------------------------------------------
    def reset_round_params(self):
        """
        Resets node parameters at the start of each round.
        Does NOT erase long‑term memory such as last_ch_round.
        """
        self.is_ch = False
        self.cluster_id = -1
        self.data = Config.PACKET_SIZE
        self.round_energy_consumed = 0
        self.incoming_packets = []
        self.aggregated_data_size = None
        self.delivered_packets = 0
