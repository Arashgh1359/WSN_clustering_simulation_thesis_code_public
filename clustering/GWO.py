# File: clustering/GWO.py

import time
import os
import csv
import numpy as np
from config import Config
from .base import BaseClustering
from fitness.calculate_fitness import calculate_fitness
from clustering.utils import (
    smart_binary_conversion,
    repair_solution,
    get_valid_indices,
    initialize_population,
    apply_solution,
    initialize_best_individual,
    apply_elitism,
    update_best_individuals,
    evaluate_verbose,
    evaluate
)

class GWO(BaseClustering):
    """
    Improved Grey Wolf Optimizer (GWO) for clustering in WSN
    Enhanced with proper solution validation and optimization techniques
    """

    def __init__(self, network, num_wolves=10, max_iters=10, weights=None):
        super().__init__(network)
        self.name = "GWO"
        self.num_wolves = max(3, num_wolves)  # Ensure at least 3 wolves for alpha, beta, delta
        self.max_iters = max_iters
        self.weights = weights
        self.network = network
        self.population = []
        self.alpha = None
        self.beta = None
        self.delta = None
        self.alpha_score = float("inf")
        self.beta_score = float("inf")
        self.delta_score = float("inf")

        # Evaluation stats
        self.fitness_calls = 0
        self.optimize_runtime = 0.0
        
        # Convergence parameters
        self.convergence_threshold = 1e-6
        self.stagnation_counter = 0
        self.max_stagnation = 5
        
        if self.network is not None:
            self.dim = len(self.network.nodes)

    def setup_phase(self):
        # 1. پاک‌سازی راندِ واقعی برای شروع
        self.network.reset_round()
        # 2. بهینه‌سازی خشک
        best_solution = self.optimize()
        # 3. پاک‌سازی پرچم‌ها
        self.network.reset_round_state()
        # 4. اعمال نهایی سرخوشه‌ها (مصرف انرژی واقعی)
        apply_solution(self , best_solution)
        # 5. گزارش دور
        # evaluate_verbose(self, best_solution, algo_name=self.name)

    def optimize(self):
        """Run the GWO optimization"""
        self.stagnation_counter = 0  # Reset at start of optimization
        # start timer for the optimization "core" work (accumulates)
        opt_start = time.time()
        # Prepare logging
        output_dir = os.path.join(
            self.network.output_dir, "individual_metrics", self.name, "fitness_logs"
        )
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, f"{self.name}_round_{self.network.round}.csv")

        with open(log_path, mode="w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["iter", "fitness", "y1", "y2", "y3", "y4", "y5", "y6", "y7"])

        # Initialize population
        avg_energy = self.network.avg_energy()
        num_alive = len(self.network.alive_nodes())
        leach_limit = max(1, int(Config.P * num_alive))
        # leach_limit = max(1, int(0.6 * num_alive))
        valid_indices = get_valid_indices(self.network.nodes, avg_energy)
        population = initialize_population(
            dim=self.dim,
            num_individuals=self.num_wolves,
            valid_indices=valid_indices,
            leach_limit=leach_limit
        )
        self.population = population

        # Initialize wolf hierarchy
        fitness_list = initialize_best_individual(self, self.population)

        self.alpha_score, _, self.alpha = fitness_list[0]
        self.beta_score, _, self.beta = fitness_list[1] if len(fitness_list) > 1 else (float("inf"), 0, self.alpha.copy())
        self.delta_score, _, self.delta = fitness_list[2] if len(fitness_list) > 2 else (float("inf"), 0, self.alpha.copy())
        
        # Store initial best for convergence tracking
        prev_alpha_score = self.alpha_score
        
        # print(f"✅ Initial alpha fitness: {self.alpha_score:.4f}")

        # Optimization loop
        for t in range(self.max_iters):
            a = 2 - t * (2 / self.max_iters)  # Linearly decreasing parameter
            
            # Update valid indices
            valid_indices = get_valid_indices(self.network.nodes, avg_energy)

            # Generate new population first, then evaluate
            new_population = []
            
            for i in range(self.num_wolves):
                X = self.population[i].astype(float)

                # Calculate position updates from alpha, beta, delta
                A1 = 2 * a * np.random.rand(self.dim) - a
                C1 = 2 * np.random.rand(self.dim)
                D_alpha = np.abs(C1 * self.alpha.astype(float) - X)
                X1 = self.alpha.astype(float) - A1 * D_alpha

                A2 = 2 * a * np.random.rand(self.dim) - a
                C2 = 2 * np.random.rand(self.dim)
                D_beta = np.abs(C2 * self.beta.astype(float) - X)
                X2 = self.beta.astype(float) - A2 * D_beta

                A3 = 2 * a * np.random.rand(self.dim) - a
                C3 = 2 * np.random.rand(self.dim)
                D_delta = np.abs(C3 * self.delta.astype(float) - X)
                X3 = self.delta.astype(float) - A3 * D_delta

                # Average position
                X_new = (X1 + X2 + X3) / 3

                # Smart binary conversion
                X_new_bin = smart_binary_conversion(X_new, valid_indices, self.dim, self.network, leach_limit)
                
                # Repair if necessary
                X_new_bin = repair_solution(X_new_bin, valid_indices, self.network)
                
                new_population.append(X_new_bin)

            # Apply elitism: keep best solutions
            # apply_elitism(new_population, [self.alpha, self.beta, self.delta])
            
            # Update population
            self.population = new_population
            
            # Update hierarchy AFTER generating new population
            updated = update_best_individuals(
                self, 
                self.population, 
                [(self.alpha_score, self.alpha),(self.beta_score, self.beta),(self.delta_score, self.delta)]
            )

            (self.alpha_score, self.alpha), (self.beta_score, self.beta), (self.delta_score, self.delta) = updated

            # DRY‑RUN LOGGING (no energy change)
            # if self.alpha is not None:
            #     # 1. reset any flags
            #     self.network.reset_round_state()
            #     # 2. mark CH flags according to alpha
            #     for idx, bit in enumerate(self.alpha):
            #         if bit and self.network.nodes[idx].is_alive and self.network.nodes[idx].energy >= self.network.avg_energy():
            #             node = self.network.nodes[idx]
            #             node.is_ch = True
            #             node.cluster_id = idx
            #     # 3. form clusters without consuming energy
            #     self._form_clusters(dry_run=True)
            #     # 4. compute and log fitness
            #     fitness, subs = calculate_fitness(self.network, self.weights, return_all=True)
            #     with open(log_path, "a", newline="") as f:
            #         writer = csv.writer(f)
            #         writer.writerow([t, f"{fitness:.6f}"] + [f"{v:.4f}" for v in subs])
            #     # 5. clear flags for next iteration
            #     self.network.reset_round_state()

            if self.alpha is not None:
                # evaluate in non-counting mode (dry-run)
                fitness, subs = evaluate(self, self.alpha, count_eval=False, return_all=True)
                with open(log_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([t, f"{fitness:.6f}"] + [f"{v:.4f}" for v in subs])

            # Check convergence AFTER updating hierarchy
            improvement = abs(prev_alpha_score - self.alpha_score)
            if improvement < self.convergence_threshold:
                self.stagnation_counter += 1
                if self.stagnation_counter >= self.max_stagnation:
                    # print(f"🏁 GWO converged at iteration {t} (stagnation: {self.stagnation_counter})")
                    break
            else:
                self.stagnation_counter = 0  # Reset counter on improvement
                
            # Update previous score for next iteration
            prev_alpha_score = self.alpha_score

            # Periodic progress report
            # if t % max(1, self.max_iters // 5) == 0:
            #     print(f"[Iter {t}] Alpha CHs: {np.sum(self.alpha)}, Fitness: {self.alpha_score:.4f}, Improvement: {improvement:.6f}")

        self.optimize_runtime += (time.time() - opt_start)

        return self.alpha
