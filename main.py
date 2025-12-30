# File: main.py
"""
Main script for running WSN clustering simulations.
"""
import random
from clustering import NoClustering, LEACH, PSO, GWO, WOA, WGWO_S, WGWO_P
from simulation import Simulation, MultiSimulation
from config import Config
from config import print_fitness_weights
import argparse
from datetime import datetime
import os

def print_simulation_settings(args, algorithms_selected):
    """Print all simulation settings nicely before starting."""
    print("\n========= Simulation Settings =========")
    print_fitness_weights()
    print(f"Mode             : {args.mode}")
    print(f"Selected Algorithms : {', '.join(algorithms_selected)}")
    if args.mode == "single":
        print(f"Seed             : {args.seed}")
        print(f"Random Seed      : {args.random_seed}")
    else:
        print(f"Number of Simulations : {args.num_simulations}")
        print(f"Random Seed      : {args.random_seed}")
    print(f"Plot Interval    : {args.plot_interval}")
    print("========================================\n")

def run_single_simulation(algorithm_class=LEACH, seed=42, plot_interval=50, random_seed=False, output_dir="results"):
    """Run a single simulation with fixed or random seed."""
    if random_seed:
        seed = random.randint(0, 100000)

    print(f"Running single simulation with {algorithm_class(None).name} (Seed={seed})...")
    sim = Simulation(algorithm_class, seed=seed, output_dir=output_dir)
    metrics = sim.run_simulation(plot_interval=plot_interval)
    print("Simulation complete!")
    return metrics

def run_multiple_simulations(algorithm_classes=[LEACH], num_simulations=Config.NUM_SIMULATIONS, plot_interval=50, random_seed=False, output_dir="results"):
    """Run multiple simulations with different topologies."""
    print(f"Running {num_simulations} simulations for each algorithm...")
    multi_sim = MultiSimulation(algorithm_classes, random_seed=random_seed, output_dir=output_dir)
    metrics = multi_sim.run_all_simulations(num_simulations=num_simulations, plot_interval=plot_interval)
    print("All simulations complete!")
    return metrics

# Available clustering algorithms
algorithm_mapping = {
    "Direct": NoClustering,
    "LEACH": LEACH,
    "PSO": PSO,
    "GWO": GWO,
    "WOA": WOA,
    "WGWOS": WGWO_S,
    "WGWOP": WGWO_P,
    # Later you can add others here easily
}

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="WSN Clustering Simulation")

    parser.add_argument("--mode", type=str, default="single", choices=["single", "multi", "sensitivity"],
                        help="Choose 'single', 'multi', or 'sensitivity' simulation mode")
    parser.add_argument("--algorithms", type=str, nargs="+", default=["LEACH"],
                        help="List of clustering algorithms to run (e.g., LEACH Direct)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Fixed random seed for single simulation mode")
    parser.add_argument("--random-seed", action="store_true",
                        help="Use random seeds for simulations (if set, random seed will be used)")
    parser.add_argument("--num-simulations", type=int, default=Config.NUM_SIMULATIONS,
                        help="Number of simulations to run per algorithm in multi mode")
    parser.add_argument("--plot-interval", type=int, default=50,
                        help="Interval (rounds) for saving network visualizations")

    args = parser.parse_args()
    
    # Define available clustering algorithms
    algorithms = []
    for alg_name in args.algorithms:
        if alg_name in algorithm_mapping:
            algorithms.append(algorithm_mapping[alg_name])
        else:
            raise ValueError(f"Algorithm '{alg_name}' not recognized. Available: {list(algorithm_mapping.keys())}")

    print_simulation_settings(args, args.algorithms)

    # ======================================================
    # Sensitivity Analysis Mode
    # ======================================================
    # This block runs a full sensitivity analysis for the chosen algorithm.
    # It loops over all combinations of stage_ratio and population_size,
    # runs multiple simulations per combination, and stores the aggregated metrics.
    # Using fixed seeds ensures that the initial node placement and energy
    # are identical across combinations for fair comparison.

    if args.mode == "sensitivity":
        # Define the range of parameters to test
        stage_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]
        pop_sizes = [5, 10, 20]
        num_simulations = 10  # Number of repeated simulations per combination

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        main_output_dir = f"results/sensitivity_WGWOS_{num_simulations}sims_{timestamp}"
        os.makedirs(main_output_dir, exist_ok=True)

        # Dictionary to store results
        all_results = {}

        # Loop over all combinations
        for stage_ratio in stage_ratios:
            for pop_size in pop_sizes:
                print(f"\n=== stage_ratio={stage_ratio}, population_size={pop_size} ===")

                # Create subfolder for this parameter combination
                output_dir = os.path.join(main_output_dir, f"stage_{stage_ratio}_pop_{pop_size}")
                os.makedirs(output_dir, exist_ok=True)

                # Build algorithm with custom parameters using lambda
                custom_algo = lambda net: WGWO_S(
                    net,
                    num_agents=pop_size,      # population_size from sensitivity loop
                    stage_ratio=stage_ratio    # stage_ratio from sensitivity loop
                )

                # Run multiple simulations for this combination
                # random_seed=False ensures reproducibility (same initial node positions & energies)
                metrics = run_multiple_simulations(
                    algorithm_classes=[custom_algo],  # Replace with desired algorithm, e.g., WGWO_S
                    num_simulations=num_simulations,
                    plot_interval=args.plot_interval,
                    random_seed=False,
                    output_dir=output_dir
                )

                # Store metrics for this combination
                all_results[(stage_ratio, pop_size)] = metrics

        print("\nSensitivity analysis complete!")
        exit()  # Stop further execution of single/multi mode

    # === Create custom output folder name ===
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    if args.mode == "single":
        algo_name = args.algorithms[0]
        seed_mode = "randomseed" if args.random_seed else f"seed{args.seed}"
        output_dir = f"results/single_{algo_name}_{seed_mode}_{timestamp}"
    else:
        algo_str = "_".join(args.algorithms)
        seed_mode = "randomseed" if args.random_seed else "fixedseed"
        output_dir = f"results/multi_{algo_str}_{args.num_simulations}sims_{seed_mode}_{timestamp}"

    os.makedirs(output_dir, exist_ok=True)

    # === Ask for confirmation ===
    proceed = input("Proceed with simulation? [y/N]: ").strip().lower()
    if proceed != 'y':
        print("Simulation aborted by user.")
        exit()

    if args.mode == "single":
        if len(args.algorithms) != 1:
            raise ValueError("In single mode, you must specify exactly ONE algorithm using --algorithms argument.")

        algorithm_name = args.algorithms[0]

        if algorithm_name not in algorithm_mapping:
            raise ValueError(f"Algorithm '{algorithm_name}' not recognized. Available: {list(algorithm_mapping.keys())}")
        
        algorithm_class = algorithm_mapping[algorithm_name]

        metrics = run_single_simulation(
            algorithm_class,
            seed=args.seed,
            plot_interval=args.plot_interval,
            random_seed=args.random_seed,
            output_dir=output_dir
        )

    else:
        # Run multiple simulations        
        metrics = run_multiple_simulations(
            algorithms, 
            num_simulations=args.num_simulations,
            plot_interval=args.plot_interval,
            random_seed=args.random_seed,
            output_dir=output_dir
            )
