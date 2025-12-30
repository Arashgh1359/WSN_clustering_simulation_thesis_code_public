# File: visualization.py
"""
Visualization module for plotting network state and performance metrics.
"""
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.lines import Line2D

class Visualizer:
    def __init__(self, output_dir="results"):
        """Initialize visualizer with output directory."""
        self.output_dir = output_dir
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Colors for different algorithms
        self.colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
        self.markers = ['o', 's', '^', 'D', 'v', '>', '<', 'p', '*', 'h']
        self.algorithms = []  # Will store algorithm names
        
    def plot_network_state(self, network, round_num, algorithm_name, sim_id=1):
        """Plot the current state of the network."""
        plt.figure(figsize=(10, 8))
        
        # Plot base station
        plt.plot(network.bs[0], network.bs[1], 'kP', markersize=15, label='Base Station')
        # Expand plot limits to always include base station
        plt.xlim(-10, max(110, network.bs[0] + 10))
        plt.ylim(-10, max(110, network.bs[1] + 10))
        
        # Plot nodes
        import itertools
        colors = itertools.cycle(self.colors)

        # Map from cluster head ID → color
        ch_color_map = {}
        for ch in network.cluster_heads():
            ch_color_map[ch.id] = next(colors)

        for node in network.nodes:
            if not node.is_alive:
                plt.plot(node.x, node.y, 'rx', markersize=8)  # Dead node
            elif node.is_ch:
                # Plot CH with its own color
                color = ch_color_map.get(node.id, 'g')
                plt.plot(node.x, node.y, marker='o', color=color, markersize=10)
                # CH → BS line
                plt.plot([node.x, network.bs[0]], [node.y, network.bs[1]], color=color, linestyle='-', linewidth=2)
            else:
                # Member node
                ch_id = node.cluster_id
                color = ch_color_map.get(ch_id, 'gray')
                plt.plot(node.x, node.y, marker='o', color=color, markersize=6)
                # Line to CH
                ch = next((n for n in network.nodes if n.id == ch_id), None)
                if ch:
                    plt.plot([node.x, ch.x], [node.y, ch.y], color=color, linestyle='--', linewidth=0.5)
                else:
                # No cluster head assigned → direct transmission to BS
                    plt.plot([node.x, network.bs[0]], [node.y, network.bs[1]], color=color, linestyle='--', linewidth=0.5)  # red dashed line

        # Create legend
        legend_elements = [
            Line2D([0], [0], marker='P', color='k', label='Base Station', markersize=10, linestyle='None'),
            Line2D([0], [0], marker='x', color='r', label='Dead Node', markersize=8, linestyle='None'),
            Line2D([0], [0], marker='o', color='black', label='Cluster Member / CH (colors)', markersize=8, linestyle='None')
        ]
        plt.legend(handles=legend_elements, loc='upper right')

        # Compute limits dynamically to include all nodes and the base station
        all_x = [node.x for node in network.nodes] + [network.bs[0]]
        all_y = [node.y for node in network.nodes] + [network.bs[1]]

        x_min = min(all_x) - 10
        x_max = max(all_x) + 10
        y_min = min(all_y) - 10
        y_max = max(all_y) + 10

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)

        # Set titles and limits
        plt.title(f'Network State - {algorithm_name} - Round {round_num}')
        plt.xlabel('X Coordinate (m)')
        plt.ylabel('Y Coordinate (m)')
        plt.grid(True,alpha=0.4)
        plt.tight_layout()
        
        # Save the figure

        # Create a separate folder per simulation (e.g., sim_1, sim_2, ...)
        algo_sim_dir = os.path.join(self.output_dir, "network_states", f"sim_{sim_id}", algorithm_name)
        os.makedirs(algo_sim_dir, exist_ok=True)

        # Save image in that folder with algorithm name and round
        filename = os.path.join(algo_sim_dir, f"round_{round_num}.png")

        plt.gca().set_aspect('equal', adjustable='box')
        plt.savefig(filename)
        plt.close()
        
    def register_algorithm(self, algorithm_name):
        """Register an algorithm for comparative plotting."""
        if algorithm_name not in self.algorithms:
            self.algorithms.append(algorithm_name)
    
    def plot_node_lifetime(self, metrics_by_algorithm):
        """Plot node lifetime comparison for all algorithms."""

        plt.figure(figsize=(12, 8))
        plt.clf()  # Clear the figure
        
        for i, algorithm_name in enumerate(metrics_by_algorithm.keys()):
            metrics = metrics_by_algorithm[algorithm_name]
            color = self.colors[i % len(self.colors)]
            marker = self.markers[i % len(self.markers)]
            
            plt.plot(metrics["rounds"], metrics["alive_nodes"], 
                    label=algorithm_name, color=color, marker=marker, markevery=max(1, len(metrics["rounds"])//20))
            
            # Mark FND, HND, LND points if available
            if metrics["FND_round"] is not None:
                # Find closest round to FND_round instead of exact match
                if metrics["FND_round"] in metrics["rounds"]:
                    idx = metrics["rounds"].index(metrics["FND_round"])
                else:
                    # Find closest round
                    closest_round = min(metrics["rounds"], key=lambda x: abs(x - metrics["FND_round"]))
                    idx = metrics["rounds"].index(closest_round)
                    metrics["FND_round"] = closest_round  # Update to closest actual round
                
                plt.scatter(metrics["FND_round"], metrics["alive_nodes"][idx],
                            marker='o', s=120, facecolors=color, edgecolors='black', linewidths=1.5, zorder=2, label='FND')
                # plt.axvline(x=metrics["FND_round"], color=FND_color, linestyle='--', alpha=0.6, linewidth=2)
            
            if metrics["HND_round"] is not None:
                # Find closest round to HND_round instead of exact match
                if metrics["HND_round"] in metrics["rounds"]:
                    idx = metrics["rounds"].index(metrics["HND_round"])
                else:
                    # Find closest round
                    closest_round = min(metrics["rounds"], key=lambda x: abs(x - metrics["HND_round"]))
                    idx = metrics["rounds"].index(closest_round)
                    metrics["HND_round"] = closest_round  # Update to closest actual round
                
                plt.scatter(metrics["HND_round"], metrics["alive_nodes"][idx],
                            marker='s', s=120, facecolors=color, edgecolors='black', linewidths=1.5, zorder=2, label='HND')
                # plt.axvline(x=metrics["HND_round"], color=HND_color, linestyle='--', alpha=0.6, linewidth=2)
                
            if metrics["LND_round"] is not None:
                # Find closest round to LND_round instead of exact match
                if metrics["LND_round"] in metrics["rounds"]:
                    idx = metrics["rounds"].index(metrics["LND_round"])
                else:
                    # Find closest round
                    closest_round = min(metrics["rounds"], key=lambda x: abs(x - metrics["LND_round"]))
                    idx = metrics["rounds"].index(closest_round)
                    metrics["LND_round"] = closest_round  # Update to closest actual round
                    
                plt.scatter(metrics["LND_round"], metrics["alive_nodes"][idx],
                            marker='^', s=120, facecolors=color, edgecolors='black', linewidths=1.5, zorder=3, label='LND')
                # plt.axvline(x=metrics["LND_round"], color=LND_color, linestyle='--', alpha=0.6, linewidth=2)
                
        plt.title('Number of Alive Nodes vs. Rounds')
        plt.xlabel('Round')
        plt.ylabel('Number of Alive Nodes')
        plt.grid(True,alpha=0.4)
        plt.legend()
        plt.tight_layout()

        # Save the figure
        filename = os.path.join(self.output_dir, "node_lifetime_comparison.png")
        plt.savefig(filename)
        plt.close()
        
    def plot_energy_consumption(self, metrics_by_algorithm):
        """Plot energy consumption comparison for all algorithms."""
        plt.figure(figsize=(12, 8))
        plt.clf()  # Clear the figure

        for i, algorithm_name in enumerate(metrics_by_algorithm.keys()):
            metrics = metrics_by_algorithm[algorithm_name]
            color = self.colors[i % len(self.colors)]
            marker = self.markers[i % len(self.markers)]
            
            plt.plot(metrics["rounds"], metrics["total_energy"], 
                    label=algorithm_name, color=color, marker=marker, markevery=max(1, len(metrics["rounds"])//20))
            
        plt.title('Total Network Energy vs. Rounds')
        plt.xlabel('Round')
        plt.ylabel('Total Energy (J)')
        plt.grid(True,alpha=0.4)
        plt.legend()
        plt.tight_layout()

        # Save the figure
        filename = os.path.join(self.output_dir, "energy_consumption_comparison.png")
        plt.savefig(filename)
        plt.close()
        
    def plot_throughput(self, metrics_by_algorithm):
        """Plot throughput comparison for all algorithms."""
        plt.figure(figsize=(12, 8))
        plt.clf()  # Clear the figure
        
        for i, algorithm_name in enumerate(metrics_by_algorithm.keys()):
            metrics = metrics_by_algorithm[algorithm_name]
            color = self.colors[i % len(self.colors)]
            marker = self.markers[i % len(self.markers)]
            
            plt.plot(metrics["rounds"], metrics["throughput"], 
                    label=algorithm_name, color=color, marker=marker, markevery=max(1, len(metrics["rounds"])//20))
            
        plt.title('Network Throughput vs. Rounds')
        plt.xlabel('Round')
        plt.ylabel('Throughput (bits/round)')
        plt.grid(True,alpha=0.4)
        plt.legend()
        plt.tight_layout()

        # Save the figure
        filename = os.path.join(self.output_dir, "throughput_comparison.png")
        plt.savefig(filename)
        plt.close()
        
    def plot_packet_delivery_ratio(self, metrics_by_algorithm):
        """Plot packet delivery ratio comparison for all algorithms."""
        plt.figure(figsize=(12, 8))
        plt.clf()  # Clear the figure
        
        for i, algorithm_name in enumerate(metrics_by_algorithm.keys()):
            metrics = metrics_by_algorithm[algorithm_name]
            color = self.colors[i % len(self.colors)]
            marker = self.markers[i % len(self.markers)]
            
            plt.plot(metrics["rounds"], metrics["packet_delivery_ratio"], 
                    label=algorithm_name, color=color, marker=marker, markevery=max(1, len(metrics["rounds"])//20))
            
        plt.title('Packet Delivery Ratio vs. Rounds')
        plt.xlabel('Round')
        plt.ylabel('PDR')
        plt.grid(True,alpha=0.4)
        plt.legend()
        plt.tight_layout()
        
        # Save the figure
        filename = os.path.join(self.output_dir, "pdr_comparison.png")
        plt.savefig(filename)
        plt.close()
        
    def plot_end_to_end_delay(self, metrics_by_algorithm):
        """Plot end-to-end delay comparison for all algorithms."""
        plt.figure(figsize=(12, 8))
        plt.clf()  # Clear the figure
        
        for i, algorithm_name in enumerate(metrics_by_algorithm.keys()):
            metrics = metrics_by_algorithm[algorithm_name]
            color = self.colors[i % len(self.colors)]
            marker = self.markers[i % len(self.markers)]
            
            plt.plot(metrics["rounds"], metrics["end_to_end_delay"], 
                    label=algorithm_name, color=color, marker=marker, markevery=max(1, len(metrics["rounds"])//20))
            
        plt.title('End-to-End Delay vs. Rounds')
        plt.xlabel('Round')
        plt.ylabel('Delay (s)')
        plt.grid(True,alpha=0.4)
        plt.legend()
        plt.tight_layout()
        
        # Save the figure
        filename = os.path.join(self.output_dir, "delay_comparison.png")
        plt.savefig(filename)
        plt.close()
        
    def plot_all_metrics(self, metrics_by_algorithm):
        """Plot all performance metrics for comparison."""
        self.plot_node_lifetime(metrics_by_algorithm)
        self.plot_energy_consumption(metrics_by_algorithm)
        self.plot_throughput(metrics_by_algorithm)
        self.plot_packet_delivery_ratio(metrics_by_algorithm)
        self.plot_end_to_end_delay(metrics_by_algorithm)
        
        # Plot summary metrics
        self.plot_summary_metrics(metrics_by_algorithm)
        # Generate and save separate performance plots for each algorithm individually
        self.plot_individual_metrics(metrics_by_algorithm)

    def plot_individual_metrics(self, metrics_by_algorithm):
        """Plot and save individual metric plots for each algorithm."""
        algo_color_map = {name: self.colors[i % len(self.colors)] for i, name in enumerate(self.algorithms)}
        for i, algorithm_name in enumerate(metrics_by_algorithm.keys()):
            metrics = metrics_by_algorithm[algorithm_name]
            algo_dir = os.path.join(self.output_dir, "individual_metrics", algorithm_name)
            os.makedirs(algo_dir, exist_ok=True)

            # Plot Delay
            plt.figure(figsize=(10, 6))
            plt.plot(metrics["rounds"], metrics["end_to_end_delay"], label="Delay", color=algo_color_map[algorithm_name])
            plt.title(f'Delay vs. Rounds - {algorithm_name}')
            plt.xlabel("Round")
            plt.ylabel("End-to-End Delay (s)")
            plt.grid(True,alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(algo_dir, "delay.png"))
            plt.close()

            # Plot Throughput
            plt.figure(figsize=(10, 6))
            plt.plot(metrics["rounds"], metrics["throughput"], label="Throughput", color=algo_color_map[algorithm_name])
            plt.title(f'Throughput vs. Rounds - {algorithm_name}')
            plt.xlabel("Round")
            plt.ylabel("Throughput (bits/round)")
            plt.grid(True,alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(algo_dir, "throughput.png"))
            plt.close()

            # Plot PDR
            plt.figure(figsize=(10, 6))
            plt.plot(metrics["rounds"], metrics["packet_delivery_ratio"], label="PDR", color=algo_color_map[algorithm_name])
            plt.title(f'Packet Delivery Ratio vs. Rounds - {algorithm_name}')
            plt.xlabel("Round")
            plt.ylabel("PDR")
            plt.grid(True,alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(algo_dir, "pdr.png"))
            plt.close()

            # Plot Total Energy
            plt.figure(figsize=(10, 6))
            plt.plot(metrics["rounds"], metrics["total_energy"], label="Total Energy", color=algo_color_map[algorithm_name])
            plt.title(f'Total Energy vs. Rounds - {algorithm_name}')
            plt.xlabel("Round")
            plt.ylabel("Energy (J)")
            plt.grid(True,alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(algo_dir, "energy.png"))
            plt.close()

            # Plot Alive Nodes with FND, HND, LND markers
            plt.figure(figsize=(10, 6))
            plt.plot(metrics["rounds"], metrics["alive_nodes"], label="Alive Nodes", color=algo_color_map[algorithm_name])
            plt.title(f'Alive Nodes vs. Rounds - {algorithm_name}')
            plt.xlabel("Round")
            plt.ylabel("Number of Alive Nodes")
            plt.grid(True,alpha=0.4)
            plt.tight_layout()

            # FND/HND/LND markers
            special_rounds = {
                "FND_round": ('o','lightblue'),
                "HND_round": ('s','orange'),
                "LND_round": ('^','lightgreen')
            }

            for key, (marker_shape, marker_color) in special_rounds.items():
                round_num = metrics.get(key)
                if round_num is not None and round_num in metrics["rounds"]:
                    idx = metrics["rounds"].index(round_num)
                    alive = metrics["alive_nodes"][idx]
                    
                    plt.scatter(round_num, alive, marker=marker_shape, s=120, facecolors=marker_color, edgecolors='black', linewidths=1.5, zorder=3, label=key.upper())
                    plt.axvline(round_num, linestyle="--", color=marker_color, alpha=0.6, linewidth=1.5, zorder=2)

            plt.legend()
            plt.savefig(os.path.join(algo_dir, "alive_nodes.png"))
            plt.close()
        
    def plot_summary_metrics(self, metrics_by_algorithm):
        """Plot summary bar charts for key metrics."""
        # Extract key metrics
        algorithm_names = list(metrics_by_algorithm.keys())
        network_lifetime = []
        FND_rounds = []
        HND_rounds = []
        LND_rounds = []
        avg_throughput = []
        avg_delay = []
        avg_pdr = []
        
        for algorithm_name in algorithm_names:
            metrics = metrics_by_algorithm[algorithm_name]
            final_metrics = {
                "network_lifetime": len(metrics["rounds"]),
                "FND_round": metrics["FND_round"] if metrics["FND_round"] is not None else 0,
                "HND_round": metrics["HND_round"] if metrics["HND_round"] is not None else 0,
                "LND_round": metrics["LND_round"] if metrics["LND_round"] is not None else 0,
                "avg_throughput": np.mean(metrics["throughput"]) if metrics["throughput"] else 0,
                "avg_delay": np.mean(metrics["end_to_end_delay"]) if metrics["end_to_end_delay"] else 0,
                "avg_pdr": np.mean(metrics["packet_delivery_ratio"]) if metrics["packet_delivery_ratio"] else 0,
            }
            
            network_lifetime.append(final_metrics["network_lifetime"])
            FND_rounds.append(final_metrics["FND_round"])
            HND_rounds.append(final_metrics["HND_round"])
            LND_rounds.append(final_metrics["LND_round"])
            avg_throughput.append(final_metrics["avg_throughput"])
            avg_delay.append(final_metrics["avg_delay"])
            avg_pdr.append(final_metrics["avg_pdr"])
        
        # Plot network lifetime metrics
        plt.figure(figsize=(12, 8))
        x = np.arange(len(algorithm_names))
        width = 0.2
        
        bars_fnd=plt.bar(x - width, FND_rounds, width, label='FND Round', color='lightblue')
        bars_hnd=plt.bar(x, HND_rounds, width, label='HND Round', color='orange')
        bars_lnd=plt.bar(x + width, LND_rounds, width, label='LND Round', color='lightgreen')

        # === Add value annotations above each bar ===
        def annotate_bars(bars, values, fmt="{:.0f}"):
            """Print the actual metric values on top of bars."""
            for bar, val in zip(bars, values):
                height = bar.get_height()
                plt.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + (0.01 * max(LND_rounds)),  # offset proportional to scale
                    fmt.format(val),
                    ha='center', va='bottom', fontsize=10, rotation=90
                )

        # Annotate each metric set
        annotate_bars(bars_fnd, FND_rounds)
        annotate_bars(bars_hnd, HND_rounds)
        annotate_bars(bars_lnd, LND_rounds)

        # === Extend y-axis limit to prevent text cutoff ===
        plt.ylim(0, 1.2 * max(LND_rounds))   # Add ~20% space above tallest bar
        
        # Labels and layout
        plt.title('Network Lifetime Metrics')
        plt.xlabel('Algorithm')
        plt.ylabel('Round')
        plt.xticks(x, algorithm_names)
        plt.legend()
        plt.grid(True, axis='y', alpha=0.4)
        plt.tight_layout()
        
        filename = os.path.join(self.output_dir, "lifetime_metrics_comparison.png")
        plt.savefig(filename)
        plt.close()
        
        # Plot other performance metrics
        plt.figure(figsize=(12, 8))

        # Prevent division by zero
        max_throughput = max(avg_throughput) if max(avg_throughput) > 0 else 1
        max_delay = max(avg_delay) if max(avg_delay) > 0 else 1

        # Normalize
        norm_throughput = [t / max_throughput for t in avg_throughput]
        norm_delay = [d / max_delay for d in avg_delay]  # Lower delay is better
        norm_pdr = avg_pdr  # Already in [0,1]
                
        width = 0.25
        bars1=plt.bar(x - width, norm_throughput, width, label='Normalized Throughput (kilobit/round)', color='skyblue')
        bars2=plt.bar(x, norm_delay, width, label='Normalized Delay (milliseconds)', color='lightcoral')
        bars3=plt.bar(x + width, norm_pdr, width, label='Packet Delivery Ratio', color='lightgreen')
        
        # === Add value annotations above each bar ===
        def annotate_bars(bars, values, fmt="{:.3f}", unit=""):
            for bar, val in zip(bars, values):
                height = bar.get_height()
                plt.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.01,
                    fmt.format(val) + unit,
                    ha='center', va='bottom', fontsize=10, rotation=90
                )

        # Convert units for display
        avg_throughput_kb = [t / 1000 for t in avg_throughput]   # from bits to kilobits
        avg_delay_ms = [d * 1000 for d in avg_delay]              # from seconds to milliseconds

        # Add actual (non-normalized) values on top of bars
        annotate_bars(bars1, avg_throughput_kb, fmt="{:.1f}", unit=" kb/r")   # Throughput: integer kilobits
        annotate_bars(bars2, avg_delay_ms, fmt="{:.2f}", unit=" ms")        # Delay: milliseconds
        annotate_bars(bars3, avg_pdr, fmt="{:.3f}", unit="")          # PDR: ratio

        # === Extend y-axis limit to prevent text cutoff ===
        max_height = max(
            max(norm_throughput),
            max(norm_delay),
            max(norm_pdr)
        )
        plt.ylim(0, max_height * 1.2)   # Add 20% extra space on top

        # Labels and appearance
        plt.title('Performance Metrics Comparison')
        plt.xlabel('Algorithm')
        plt.ylabel('Normalized Value')
        plt.xticks(x, algorithm_names)
        plt.legend()
        plt.grid(True, axis='y', alpha=0.4)
        plt.tight_layout()
        
        filename = os.path.join(self.output_dir, "performance_metrics_comparison.png")
        plt.savefig(filename)
        plt.close()
