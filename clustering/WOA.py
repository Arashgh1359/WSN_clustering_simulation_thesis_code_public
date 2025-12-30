# File: clustering/WOA.py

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

class WOA(BaseClustering):
    """
    Fixed Whale Optimization Algorithm (WOA) for WSN clustering.
    
    """

    def __init__(self, network, num_whales=10, max_iters=10, weights=None):
        super().__init__(network)
        self.name = "WOA"
        self.num_whales = num_whales
        self.max_iters = max_iters
        self.weights = weights
        self.network = network
        self.population = []


        self.gbest = None


        self.gbest_score = float("inf")

        # Evaluation stats
        self.fitness_calls = 0
        self.optimize_runtime = 0.0        

        # convergence parameters
        self.convergence_threshold = 1e-6
        self.stagnation_counter = 0
        self.max_stagnation = 5

        if self.network is not None:
            self.dim = len(self.network.nodes)

    def setup_phase(self):
        """Reset the round and run optimization algorithm."""
        self.network.reset_round()

        best_solution = self.optimize()

        self.network.reset_round_state()

        apply_solution(self , best_solution)

        # evaluate_verbose(self, best_solution, algo_name=self.name)
        
    def optimize(self):
        """Run the WOA optimization"""
        self.stagnation_counter = 0  # Reset at start of optimization
        # start timer for the optimization "core" work (accumulates)
        opt_start = time.time()        
        # Prepare logging
        output_dir = os.path.join(
            self.network.output_dir, "individual_metrics", self.name, "fitness_logs"
        )
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, f"{self.name}_round_{self.network.round}.csv")

        with open(log_path, mode='w', newline='') as f:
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
            num_individuals=self.num_whales,
            valid_indices=valid_indices,
            leach_limit=leach_limit
        )
        self.population = population

        # Evaluate initial population
        fitness_list = initialize_best_individual(self, self.population)

        self.gbest_score, _, self.gbest = fitness_list[0]


       
        # Store initial best for convergence tracking
        prev_best_score = self.gbest_score

        # print(f"✅ Initial gbest fitness: {self.gbest_score:.4f}")

        # Optimization loop
        for t in range(self.max_iters):
            a = 2 - t * (2 / self.max_iters)  # linearly decreasing from 2 to 0

            # Update valid indices for current iteration
            valid_indices = get_valid_indices(self.network.nodes, avg_energy)

            # Generate new population first, then evaluate
            new_population = []

            for i in range(self.num_whales):
                X = self.population[i].astype(float)  # Convert to float for calculations

                r1 = np.random.rand()
                A = 2 * a * r1 - a
                C = 2 * np.random.rand()
                l = np.random.uniform(-1, 1)
                p = np.random.rand()

                # WOA position update
                if p < 0.5:
                    if abs(A) < 1 and self.gbest is not None:
                        D = abs(C * self.gbest.astype(float) - X)
                        X_new = self.gbest.astype(float) - A * D
                    else:
                        rand_sol = self.population[np.random.randint(self.num_whales)].astype(float)
                        D = abs(C * rand_sol - X)
                        X_new = rand_sol - A * D
                else:
                    if self.gbest is not None:
                        dist = np.linalg.norm(self.gbest.astype(float) - X)
                        X_new = dist * np.exp(0.1 * l) * np.cos(2 * np.pi * l) + self.gbest.astype(float)
                    else:
                        X_new = X.copy()

                # Smart binary conversion
                X_new_bin = smart_binary_conversion(X_new, valid_indices, self.dim, self.network, leach_limit)

                # Repair if necessary
                X_new_bin = repair_solution(X_new_bin, valid_indices, self.network)

                new_population.append(X_new_bin)

            # Apply elitism: keep best solutions
            # apply_elitism(new_population, [self.gbest])

            # Update population
            self.population = new_population
            
            # Evaluate population AFTER generating new population
            updated = update_best_individuals(
                self, 
                self.population, 
                [(self.gbest_score, self.gbest)]
            )

            (self.gbest_score, self.gbest) = updated[0]

            # DRY‑RUN LOGGING (no energy change)
            if self.gbest is not None:
                # 1. reset any flags
                self.network.reset_round_state()
                # 2. mark CH flags according to gbest
                for i, bit in enumerate(self.gbest):
                    if bit and self.network.nodes[i].is_alive and self.network.nodes[i].energy >= self.network.avg_energy():
                        node = self.network.nodes[i]
                        node.is_ch = True
                        node.cluster_id = i
                # 3. form clusters without consuming energy
                self._form_clusters(dry_run=True)
                # 4. compute and log fitness
                # fitness, subs = calculate_fitness(self.network, self.weights, return_all=True)
                fitness, subs = evaluate(self, self.gbest, count_eval=False, return_all=True)
                with open(log_path, "a", newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([t, f"{fitness:.6f}"] + [f"{v:.4f}" for v in subs])
                # 5. clear flags for next iteration
                self.network.reset_round_state()

            # Check convergence AFTER updating
            improvement = abs(prev_best_score - self.gbest_score)
            if improvement < self.convergence_threshold:
                self.stagnation_counter += 1
                if self.stagnation_counter >= self.max_stagnation:
                    # print(f"🏁 WOA converged at iteration {t} (stagnation: {self.stagnation_counter})")
                    break
            else:
                self.stagnation_counter = 0  # Reset counter on improvement
            
            # Update previous score for next iteration
            prev_best_score = self.gbest_score

            # Periodic progress report
            # if t % max(1, self.max_iters // 5) == 0:
            #     print(f"[Iter {t}] CHs: {np.sum(self.gbest)}, Fitness: {self.gbest_score:.4f}, Improvement: {improvement:.6f}")

        self.optimize_runtime += (time.time() - opt_start)

        return self.gbest   
