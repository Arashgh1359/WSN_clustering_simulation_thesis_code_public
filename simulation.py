# File: simulation.py
"""
Simulation module for running WSN clustering simulations.
"""
import csv
import os
import time
import random
import numpy as np
from network import Network
from metrics import MetricsCollector
from visualization import Visualizer
from config import Config

class Simulation:
    def __init__(self, clustering_algorithm_class, seed=None, output_dir="results"):
        """Initialize simulation with specific clustering algorithm."""
        self.clustering_algorithm_class = clustering_algorithm_class
        self.seed = seed
        self.output_dir = output_dir # Where to dump all plots & logs
        self.network = None
        self.clustering_algorithm = None
        self.metrics_collector = None
        self.visualizer = Visualizer(output_dir=self.output_dir) # Pass same output_dir into the visualizer

    def setup(self):
        """Set up the simulation with fresh network and algorithm."""
        self.network = Network(seed=self.seed)        
        self.network.output_dir = self.output_dir # make output_dir available on the network (for PSO, etc.)
        self.clustering_algorithm = self.clustering_algorithm_class(self.network)        
        self.clustering_algorithm.output_dir = self.output_dir # also give the algorithm direct access
        self.metrics_collector = MetricsCollector(self.network)
        self.visualizer.register_algorithm(self.clustering_algorithm.name)
        
    def run_simulation(self, plot_interval=10):
        """Run the simulation until network dies or max rounds reached."""
        self.setup()
        
        # Initialize first round
        self.network.round = 0
        
        while self.network.is_network_alive() and self.network.round < Config.MAX_ROUNDS:
            # Increment round counter
            self.network.round += 1
            current_round = self.network.round
            
            # Setup phase - select cluster heads and form clusters
            self.clustering_algorithm.setup_phase()
            
            # Steady phase - data transmission
            self.clustering_algorithm.steady_phase()
            
            # Collect metrics
            self.metrics_collector.collect_round_metrics()
            
            # Plot network state periodically
            if current_round % plot_interval == 0 or current_round == 1:
                self.visualizer.plot_network_state(
                    self.network, 
                    current_round, 
                    self.clustering_algorithm.name,
                    sim_id=self.seed
                )
                
            # Print progress
            if current_round % 50 == 0:
                alive = len(self.network.alive_nodes())
                dead = len(self.network.dead_nodes())
                energy = self.network.total_energy()
                print(f"Round {current_round}: Alive={alive}, Dead={dead}, Energy={energy:.4f}J")
                
            # Check if all nodes are dead
            if not self.network.alive_nodes():
                print(f"All nodes are dead at round {current_round}")
                break
                
        # Final visualization
        self.visualizer.plot_network_state(
            self.network, 
            self.network.round, 
            self.clustering_algorithm.name,
            sim_id=self.seed
        )

        # -----------------------------------------------
        # Save FND, HND, LND rounds for this simulation
        # -----------------------------------------------
        # metrics = self.metrics_collector.get_all_metrics()
        # FND = metrics.get("FND_round", None)
        # HND = metrics.get("HND_round", None)
        # LND = metrics.get("LND_round", None)

        # fnd_log_path = os.path.join(self.output_dir, "FND_HND_LND.csv")

        # # If file does not exist, create it with header
        # file_exists = os.path.isfile(fnd_log_path)
        # with open(fnd_log_path, mode="a", newline="") as file:
        #     writer = csv.writer(file)
        #     if not file_exists:
        #         writer.writerow(["Algorithm", "Seed", "FND_Round", "HND_Round", "LND_Round"])
        #     writer.writerow([self.clustering_algorithm.name, self.seed, FND, HND, LND])
        # -----------------------------------------------

        # Return collected metrics
        return self.metrics_collector.get_all_metrics()


class MultiSimulation:
    """Runs multiple simulations with different topologies and averages results."""
    
    def __init__(self, clustering_algorithm_classes, random_seed=False, output_dir="results"):
        """Initialize with list of clustering algorithm classes to compare."""
        self.random_seed = random_seed
        self.clustering_algorithm_classes = clustering_algorithm_classes
        self.output_dir = output_dir
        self.visualizer = Visualizer(output_dir=output_dir)
        for algo_class in clustering_algorithm_classes:
            # Create temporary instance just to get name
            temp_network = Network()
            temp_algo = algo_class(temp_network)
            self.visualizer.register_algorithm(temp_algo.name)
        
    def run_all_simulations(self, num_simulations=Config.NUM_SIMULATIONS, plot_interval=100):
        all_metrics = {algo_class(Network()).name: None for algo_class in self.clustering_algorithm_classes}
        # Step 1: Generate list of seeds
        if self.random_seed:
            seeds = [random.randint(0, 100000) for _ in range(num_simulations)]
        else:
            seeds = list(range(1, num_simulations + 1))
        
        # -------------------------------
        # === Create CSV file for runtimes ===
        # This will be shared by all algorithms and all runs
        # -------------------------------
        time_log_path = os.path.join(self.output_dir, "simulation_metrics.csv")
        with open(time_log_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "Algorithm", "Run_Index", "Seed", "Exec_Time(s)",
                "Opt_Runtime(s)", "Fitness_Evals",
                "FND_Round", "HND_Round", "LND_Round",
                "Avg_Throughput", "Avg_Delay", "Avg_PDR"
            ])
        # -------------------------------

        # Run simulations for each algorithm
        for algo_class in self.clustering_algorithm_classes:
            temp_network = Network()
            algo_name = algo_class(temp_network).name
            print(f"\nRunning simulations for {algo_name}...")
            
            # Initialize metrics storage with empty lists for all metrics
            aggregated_metrics = None
            metrics_accumulator = {}
            
            # Run multiple simulations with different seeds
            for sim_num in range(1, num_simulations + 1):
                print(f"\nSimulation {sim_num}/{num_simulations} for {algo_name}")
                seed = seeds[sim_num - 1]  # Get seed from pre-generated list

                # -------------------------------
                # Measure runtime of one simulation
                # -------------------------------
                start_time = time.time()  # ⏱ start timer
                
                simulation = Simulation(algo_class, seed=seed, output_dir=self.output_dir)
                metrics = simulation.run_simulation(plot_interval=plot_interval)
                
                end_time = time.time()    # ⏱ end timer
                runtime = end_time - start_time

                # -------------------------------
                # Build final_metrics from the returned metrics dict
                # (place this right after computing `runtime`)
                # -------------------------------
                FND = metrics.get("FND_round", None)
                HND = metrics.get("HND_round", None)
                LND = metrics.get("LND_round", None)

                avg_throughput = float(np.mean(metrics.get("throughput", []))) if metrics.get("throughput") else 0.0
                avg_delay = float(np.mean(metrics.get("end_to_end_delay", []))) if metrics.get("end_to_end_delay") else 0.0
                avg_pdr = float(np.mean(metrics.get("packet_delivery_ratio", []))) if metrics.get("packet_delivery_ratio") else 0.0

                # get optimization stats from the algorithm instance
                fitness_evals = getattr(simulation.clustering_algorithm, "fitness_calls", None)
                opt_runtime = getattr(simulation.clustering_algorithm, "optimize_runtime", None)

                # Now append a full summary row (includes runtime + FND/HND/LND + averages)
                with open(time_log_path, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([
                        algo_name,
                        sim_num,
                        seed,
                        runtime,
                        opt_runtime,
                        fitness_evals,
                        FND,
                        HND,
                        LND,
                        avg_throughput,
                        avg_delay,
                        avg_pdr
                    ])
                # -------------------------------

                # Store runtime inside metrics
                metrics["runtime"] = runtime
                metrics["opt_runtime"] = opt_runtime
                metrics["fitness_evals"] = fitness_evals
                print(f"⏱ Runtime for Simulation {sim_num}: {runtime:.2f} seconds")
                # print(f"⏱ Runtime for Optimization {sim_num}: {opt_runtime:.2f} seconds")
                print(f"⏱ Runtime for Optimization {sim_num}: {opt_runtime:.2f} seconds" 
                    if opt_runtime is not None else 
                    f"⏱ Runtime for Optimization {sim_num}: N/A")
                # -------------------------------
                                                
                # First simulation - initialize structure
                if aggregated_metrics is None:
                    aggregated_metrics = {key: [] if isinstance(metrics[key], list) else None for key in metrics.keys()}
                    metrics_accumulator = {key: [] for key in metrics.keys() if isinstance(metrics[key], list)}
                
                # Store metrics for later averaging
                for key, values in metrics.items():
                    if isinstance(values, list):
                        # Store all simulation data separately
                        metrics_accumulator[key].append(values)
                    else:
                        # For special metrics like FND_round, take the average
                        if metrics[key] is not None:
                            if aggregated_metrics[key] is None:
                                aggregated_metrics[key] = metrics[key]
                            else:
                                aggregated_metrics[key] = (aggregated_metrics[key] * (sim_num - 1) + metrics[key]) / sim_num
            
            # Calculate averages for list metrics
            for key in metrics_accumulator:
                # Find max length of all simulation results
                max_len = max(len(sim_data) for sim_data in metrics_accumulator[key])
                aggregated_metrics[key] = [0] * max_len
                
                # Average the values across all simulations
                for round_idx in range(max_len):
                    values_sum = 0
                    count = 0
                    
                    for sim_data in metrics_accumulator[key]:
                        if round_idx < len(sim_data):
                            values_sum += sim_data[round_idx]
                            count += 1
                    
                    if count > 0:
                        aggregated_metrics[key][round_idx] = values_sum / count
            
            # Store final aggregated metrics for this algorithm
            all_metrics[algo_name] = aggregated_metrics
        
        # Generate comparison plots  
        self.visualizer.plot_all_metrics(all_metrics)
        
        return all_metrics