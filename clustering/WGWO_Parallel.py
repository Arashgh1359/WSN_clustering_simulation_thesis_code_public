# File: clustering/WGWO_Parallel.py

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
    evaluate
)

class WGWO_P(BaseClustering):
    """
    Hybrid Whale–Grey Wolf Optimizer (WGWO) for clustering in WSN
    Based on 2020 paper: Hybrid WGWO whale grey wolf optimization-based
    novel energy-efficient clustering for EH-WSNs.
    """

    def __init__(self, network, num_agents=10, max_iters=10, weights=None):
        super().__init__(network)
        self.name = "WGWO_P"
        self.num_agents = max(3, num_agents)
        self.max_iters = max_iters
        self.weights = weights
        self.network = network
        self.population = []
        self.fitness_evals = 0
        self.optimize_runtime = 0.0

        # GWO hierarchy
        self.alpha = None
        self.beta = None
        self.delta = None
        self.alpha_score = float("inf")
        self.beta_score = float("inf")
        self.delta_score = float("inf")

        # WOA best
        self.gbest = None
        self.gbest_score = float("inf")

        # Convergence parameters
        self.convergence_threshold = 1e-6
        self.stagnation_counter = 0
        self.max_stagnation = 5

        if self.network is not None:
            self.dim = len(self.network.nodes)

    def setup_phase(self):
        self.network.reset_round()
        best_solution = self.optimize()
        self.network.reset_round_state()
        apply_solution(self, best_solution)

    def optimize(self):
        """
        Run the hybrid WGWO optimization loop.
        
        Idea:
        - Start with a shared initial population.
        - Both GWO and WOA update this population independently in each iteration.
        - At the end of each iteration, select the global best solution among both algorithms.
        - The algorithm that produced the global best keeps its entire population.
        - The other algorithm replaces its worst individual with this global best.
        """
        self.stagnation_counter = 0  # Reset at start of optimization

        # Start timer for the optimization work (accumulate across calls)
        opt_start = time.time()

        # === Prepare logging ===
        output_dir = os.path.join(
            self.network.output_dir, "individual_metrics", self.name, "fitness_logs"
        )
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, f"{self.name}_round_{self.network.round}.csv")

        with open(log_path, mode="w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["iter", "fitness", "y1", "y2", "y3", "y4", "y5", "y6", "y7"])

        # === Initialization (shared) ===
        avg_energy = self.network.avg_energy()
        num_alive = len(self.network.alive_nodes())
        leach_limit = max(1, int(Config.P * num_alive))
        # leach_limit = max(1, int(0.1 * num_alive))
        valid_indices = get_valid_indices(self.network.nodes, avg_energy)

        # Shared initial population used for both GWO and WOA
        shared_population = initialize_population(
            dim=self.dim,
            num_individuals=self.num_agents,
            valid_indices=valid_indices,
            leach_limit=leach_limit
        )

        # Evaluate initial population and set trackers
        fitness_list = initialize_best_individual(self, shared_population)

        self.alpha_score, _, self.alpha = fitness_list[0]
        self.beta_score, _, self.beta = (
            fitness_list[1] if len(fitness_list) > 1 else (float("inf"), 0, self.alpha.copy())
        )
        self.delta_score, _, self.delta = (
            fitness_list[2] if len(fitness_list) > 2 else (float("inf"), 0, self.alpha.copy())
        )
        self.gbest_score, _, self.gbest = fitness_list[0]

        # Separate working populations for each algorithm
        gwo_population = shared_population.copy()
        woa_population = shared_population.copy()

        prev_best_score = self.gbest_score

        # === Main optimization loop ===
        for t in range(self.max_iters):
            # Linearly decreasing parameter 'a' (common in GWO/WOA)
            a = 2 - t * (2 / self.max_iters)

            # Update valid indices in case energy levels change
            valid_indices = get_valid_indices(self.network.nodes, avg_energy)

            # -------------------------------
            # Step 1: GWO population update
            # -------------------------------
            new_gwo_population = []
            for i in range(self.num_agents):
                X = gwo_population[i].astype(float)

                # Positions updated with alpha, beta, delta hierarchy
                A1, C1 = 2 * a * np.random.rand(self.dim) - a, 2 * np.random.rand(self.dim)
                D_alpha = np.abs(C1 * self.alpha.astype(float) - X)
                X1 = self.alpha.astype(float) - A1 * D_alpha

                A2, C2 = 2 * a * np.random.rand(self.dim) - a, 2 * np.random.rand(self.dim)
                D_beta = np.abs(C2 * self.beta.astype(float) - X)
                X2 = self.beta.astype(float) - A2 * D_beta

                A3, C3 = 2 * a * np.random.rand(self.dim) - a, 2 * np.random.rand(self.dim)
                D_delta = np.abs(C3 * self.delta.astype(float) - X)
                X3 = self.delta.astype(float) - A3 * D_delta

                # Average the three guides
                gwo_X_new = (X1 + X2 + X3) / 3

                # Convert to binary and repair
                gwo_X_new_bin = smart_binary_conversion(
                    gwo_X_new, valid_indices, self.dim, self.network, leach_limit
                )
                gwo_X_new_bin = repair_solution(gwo_X_new_bin, valid_indices, self.network)
                new_gwo_population.append(gwo_X_new_bin)

            gwo_population = new_gwo_population

            # -------------------------------
            # Step 2: WOA population update
            # -------------------------------
            new_woa_population = []
            for i in range(self.num_agents):
                X = woa_population[i].astype(float)

                # Whale update equations
                r1, l, p = np.random.rand(), np.random.uniform(-1, 1), np.random.rand()
                A = 2 * a * r1 - a
                C = 2 * np.random.rand()

                if p < 0.5:
                    if abs(A) < 1:
                        # Encircling the best
                        D = abs(C * self.gbest.astype(float) - X)
                        woa_X_new = self.gbest.astype(float) - A * D
                    else:
                        # Exploration using a random solution
                        rand_sol = woa_population[np.random.randint(self.num_agents)].astype(float)
                        D = abs(C * rand_sol - X)
                        woa_X_new = rand_sol - A * D
                else:
                    # Spiral update (bubble-net attacking method)
                    dist = np.linalg.norm(self.gbest.astype(float) - X)
                    woa_X_new = dist * np.exp(0.1 * l) * np.cos(2 * np.pi * l) + self.gbest.astype(float)

                # Convert to binary and repair
                woa_X_new_bin = smart_binary_conversion(
                    woa_X_new, valid_indices, self.dim, self.network, leach_limit
                )
                woa_X_new_bin = repair_solution(woa_X_new_bin, valid_indices, self.network)
                new_woa_population.append(woa_X_new_bin)

            woa_population = new_woa_population

            # -------------------------------
            # Step 3: Evaluate best individuals
            # -------------------------------
            gwo_best_score, gwo_best = update_best_individuals(
                self, gwo_population, [(float("inf"), None)]
            )[0]
            woa_best_score, woa_best = update_best_individuals(
                self, woa_population, [(float("inf"), None)]
            )[0]

            # -------------------------------
            # Step 4: Global best selection
            # -------------------------------
            if gwo_best_score < woa_best_score:
                # GWO found the best
                global_best_score, global_best = gwo_best_score, gwo_best

                woa_fitness = []
                for ind in woa_population:
                    # evaluate applies solution, forms clusters (dry-run) and resets state
                    fitness = evaluate(self, ind, count_eval=True, return_all=False)
                    woa_fitness.append(fitness)
                worst_idx = int(np.argmax(woa_fitness))
                woa_population[worst_idx] = global_best.copy()

            else:
                # WOA found the best
                global_best_score, global_best = woa_best_score, woa_best

                gwo_fitness = []
                for ind in gwo_population:
                    fitness = evaluate(self, ind, count_eval=True, return_all=False)
                    gwo_fitness.append(fitness)
                worst_idx = int(np.argmax(gwo_fitness))
                gwo_population[worst_idx] = global_best.copy()

            # Update trackers
            self.alpha, self.alpha_score = global_best.copy(), global_best_score
            self.gbest, self.gbest_score = global_best.copy(), global_best_score

            # -------------------------------
            # Step 5: Logging (dry-run clustering)
            # -------------------------------
            if global_best is not None:
                self.network.reset_round_state()
                for idx, bit in enumerate(self.alpha):
                    if bit and self.network.nodes[idx].is_alive and \
                       self.network.nodes[idx].energy >= self.network.avg_energy():
                        node = self.network.nodes[idx]
                        node.is_ch = True
                        node.cluster_id = idx

                # use evaluate in non-counting mode for logging (dry-run)
                fitness, subs = evaluate(self, self.alpha, count_eval=False, return_all=True)
                with open(log_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([t, f"{fitness:.6f}"] + [f"{v:.4f}" for v in subs])
                # evaluate already resets the network state

            # -------------------------------
            # Step 6: Convergence check
            # -------------------------------
            improvement = abs(prev_best_score - global_best_score)
            if improvement < self.convergence_threshold:
                self.stagnation_counter += 1
                if self.stagnation_counter >= self.max_stagnation:
                    # print(f"🏁 WGWO_P converged at iteration {t}")
                    break
            else:
                self.stagnation_counter = 0

            prev_best_score = global_best_score

            # Progress print
            # if t % max(1, self.max_iters // 5) == 0:
            #     print(
            #         f"[Iter {t}] Hybrid best CHs: {np.sum(self.alpha)}, "
            #         f"Fitness: {self.alpha_score:.4f}, Improvement: {improvement:.6f}"
            #     )

        # === End of loop: apply elitism and update trackers ===
        # apply_elitism(gwo_population, [self.alpha, self.beta, self.delta, self.gbest])
        # apply_elitism(woa_population, [self.alpha, self.beta, self.delta, self.gbest])

        # Update GWO hierarchy
        updated_gwo = update_best_individuals(
            self,
            gwo_population,
            [(self.alpha_score, self.alpha),
             (self.beta_score, self.beta),
             (self.delta_score, self.delta)]
        )
        (self.alpha_score, self.alpha), (self.beta_score, self.beta), (self.delta_score, self.delta) = updated_gwo

        # Update WOA gbest
        updated_woa = update_best_individuals(self, woa_population, [(self.gbest_score, self.gbest)])
        (self.gbest_score, self.gbest) = updated_woa[0]

        # accumulate optimize runtime for this call
        self.optimize_runtime += (time.time() - opt_start)

        return global_best
