# File: clustering/PSO.py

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

class PSO(BaseClustering):
    """
    Particle Swarm Optimization (PSO) for WSN clustering.
    Fully compatible with GWO/WOA structure for fair comparison.
    Only the optimization kernel is PSO; all other parts (setup_phase,
    population initialization, dry-run logging, convergence check, CH assignment)
    remain identical for a fair benchmark.
    """

    def __init__(self, network, num_particles=10, max_iters=10, weights=None):
        """
        Initialize PSO with network, population size, max iterations, and fitness weights.
        """
        super().__init__(network)
        self.name = "PSO"
        self.num_particles = num_particles
        self.max_iters = max_iters
        self.weights = weights
        self.network = network
        self.population = []        # Current particle positions
        self.velocities = []        # Particle velocities
        self.pbest = []             # Personal best positions
        self.pbest_scores = []      # Personal best fitness scores
        self.gbest = None           # Global best position
        self.gbest_score = float("inf")  # Global best fitness
        self.fitness_calls = 0         # cumulative number of fitness evaluations (real ones)
        self.optimize_runtime = 0.0    # accumulated time spent inside optimize()

        # Convergence control
        self.convergence_threshold = 1e-6
        self.stagnation_counter = 0
        self.max_stagnation = 5

        if self.network is not None:
            self.dim = len(self.network.nodes)  # Number of decision variables (nodes)

    def setup_phase(self):
        """
        Reset the round, run PSO optimization, and apply the best solution.
        Dry-run logging and CH assignment are included automatically.
        """
        self.network.reset_round()
        best_solution = self.optimize()
        self.network.reset_round_state()
        apply_solution(self, best_solution)
        # Optional verbose evaluation
        # evaluate_verbose(self, best_solution, algo_name=self.name)

    def optimize(self):
        """
        Execute PSO optimization loop.
        Updates particles using velocity and position rules, maintains personal bests (pbest)
        and global best (gbest). Logging, convergence check, and dry-run CH assignment
        are identical to GWO/WOA implementations for fair comparison.
        """
        self.stagnation_counter = 0

        # start timer for the optimization "core" work (accumulates)
        opt_start = time.time()

        # ----------------------------
        # Prepare logging (same as GWO/WOA)
        # ----------------------------
        output_dir = os.path.join(
            self.network.output_dir, "individual_metrics", self.name, "fitness_logs"
        )
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, f"{self.name}_round_{self.network.round}.csv")
        with open(log_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["iter", "fitness", "y1", "y2", "y3", "y4", "y5", "y6", "y7"])

        # ----------------------------
        # Initialize population and velocities
        # ----------------------------
        avg_energy = self.network.avg_energy()
        num_alive = len(self.network.alive_nodes())
        # leach_limit = max(1, int(Config.P * num_alive))
        leach_limit = max(1, int(0.6 * num_alive))
        valid_indices = get_valid_indices(self.network.nodes, avg_energy)

        # Initialize particle positions
        population = initialize_population(
            dim=self.dim,
            num_individuals=self.num_particles,
            valid_indices=valid_indices,
            leach_limit=leach_limit
        )
        self.population = population

        # Initialize velocities to zero
        self.velocities = [np.zeros(self.dim) for _ in range(self.num_particles)]

        # ----------------------------
        # Initialize personal bests (pbest) and scores
        # ----------------------------
        fitness_list = initialize_best_individual(self, self.population)
        self.pbest = [ind.copy() for _, _, ind in fitness_list]
        self.pbest_scores = [score for score, _, _ in fitness_list]

        # Initialize global best (gbest)
        best_idx = np.argmin(self.pbest_scores)
        self.gbest = self.pbest[best_idx].copy()
        self.gbest_score = self.pbest_scores[best_idx]
        prev_best_score = self.gbest_score

        # ----------------------------
        # PSO hyperparameters
        # ----------------------------
        w = 0.5      # Inertia weight
        c1 = 1.5     # Cognitive coefficient
        c2 = 1.5     # Social coefficient

        # ----------------------------
        # Optimization loop
        # ----------------------------
        for t in range(self.max_iters):
            valid_indices = get_valid_indices(self.network.nodes, avg_energy)
            new_population = []

            for i in range(self.num_particles):
                X = self.population[i].astype(float)
                V = self.velocities[i]

                # ----------------------------
                # PSO velocity update: standard formula
                # ----------------------------
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                V_new = w * V + c1 * r1 * (self.pbest[i].astype(float) - X) + c2 * r2 * (self.gbest.astype(float) - X)
                X_new = X + V_new

                # ----------------------------
                # Binary conversion and repair
                # ----------------------------
                X_new_bin = smart_binary_conversion(X_new, valid_indices, self.dim, self.network, leach_limit)
                X_new_bin = repair_solution(X_new_bin, valid_indices, self.network)

                # Store updated velocity and new particle
                self.velocities[i] = V_new
                new_population.append(X_new_bin)

            # ----------------------------
            # Apply elitism (commented out by default)
            # Uncomment below if you want to keep best solutions explicitly
            # ----------------------------
            # apply_elitism(new_population, [self.gbest])
            # apply_elitism(new_population, [self.alpha, self.beta, self.delta])  # from GWO

            # Update population
            self.population = new_population

            # ----------------------------
            # Update personal bests and global best
            # ----------------------------
            updated = []
            for i, particle in enumerate(self.population):
                # score = evaluate(self, particle)
                score = evaluate(self, particle, count_eval=True, return_all=False)
                if score < self.pbest_scores[i]:
                    self.pbest[i] = particle.copy()
                    self.pbest_scores[i] = score
                updated.append((self.pbest_scores[i], self.pbest[i]))
            # Find global best
            best_idx = np.argmin([u[0] for u in updated])
            self.gbest_score, self.gbest = updated[best_idx]
            # ----------------------------
            # Dry-run CH assignment and fitness logging
            # ----------------------------
            if self.gbest is not None:
                self.network.reset_round_state()
                for i, bit in enumerate(self.gbest):
                    if bit and self.network.nodes[i].is_alive and self.network.nodes[i].energy >= self.network.avg_energy():
                        node = self.network.nodes[i]
                        node.is_ch = True
                        node.cluster_id = i

                # use evaluate in non-counting mode for logging (dry-run)
                fitness, subs = evaluate(self, self.gbest, count_eval=False, return_all=True)
                with open(log_path, "a", newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([t, f"{fitness:.6f}"] + [f"{v:.4f}" for v in subs])
                # evaluate already resets the network state internally

            # ----------------------------
            # Convergence check
            # ----------------------------
            improvement = abs(prev_best_score - self.gbest_score)
            if improvement < self.convergence_threshold:
                self.stagnation_counter += 1
                if self.stagnation_counter >= self.max_stagnation:
                    # print(f"🏁 PSO converged at iteration {t} (stagnation: {self.stagnation_counter})")
                    break
            else:
                self.stagnation_counter = 0

            prev_best_score = self.gbest_score

            # ----------------------------
            # Periodic progress report
            # ----------------------------
            # if t % max(1, self.max_iters // 5) == 0:
            #     print(f"[Iter {t}] CHs: {np.sum(self.gbest)}, Fitness: {self.gbest_score:.4f}, Improvement: {improvement:.6f}")

        # accumulate optimize runtime for this call
        self.optimize_runtime += (time.time() - opt_start)

        return self.gbest
