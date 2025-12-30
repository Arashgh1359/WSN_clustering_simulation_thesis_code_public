# File: clustering/WGWO_Serial.py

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

class WGWO_S(BaseClustering):
    """
    Hybrid Whale–Grey Wolf Optimizer (WGWO) for clustering in WSN
    Based on 2020 paper + staged control (GWO → WOA).
    """

    def __init__(self, network, num_agents=10, max_iters=10, weights=None, stage_ratio=0.7):
        super().__init__(network)
        self.name = "WGWO_S"
        self.num_agents = max(3, num_agents)
        self.max_iters = max_iters
        self.stage_ratio = stage_ratio  # percentage of iterations for GWO phase
        self.weights = weights
        self.network = network
        self.population = []
        self.fitness_calls = 0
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
        Run the staged WGWO optimization loop.

        Stage idea:
        - First part of iterations (stage_ratio): use GWO mechanics.
        - Remaining iterations: use WOA mechanics.
        - At the end of each iteration, keep track of the global best solution.
        """
        self.stagnation_counter = 0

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
        valid_indices = get_valid_indices(self.network.nodes, avg_energy)

        shared_population = initialize_population(
            dim=self.dim,
            num_individuals=self.num_agents,
            valid_indices=valid_indices,
            leach_limit=leach_limit
        )

        fitness_list = initialize_best_individual(self, shared_population)

        self.alpha_score, _, self.alpha = fitness_list[0]
        self.beta_score, _, self.beta = (
            fitness_list[1] if len(fitness_list) > 1 else (float("inf"), 0, self.alpha.copy())
        )
        self.delta_score, _, self.delta = (
            fitness_list[2] if len(fitness_list) > 2 else (float("inf"), 0, self.alpha.copy())
        )
        self.gbest_score, _, self.gbest = fitness_list[0]

        population = shared_population.copy()
        prev_best_score = self.gbest_score

        # Stage boundary for switching from GWO → WOA
        stage_boundary = int(self.stage_ratio * self.max_iters)

        # === Main loop ===
        for t in range(self.max_iters):
            a = 2 - t * (2 / self.max_iters)  # linearly decreasing factor
            valid_indices = get_valid_indices(self.network.nodes, avg_energy)

            new_population = []

            if t < stage_boundary:
                # -------------------------------
                # Stage 1: GWO update
                # -------------------------------
                for i in range(self.num_agents):
                    X = population[i].astype(float)

                    A1, C1 = 2 * a * np.random.rand(self.dim) - a, 2 * np.random.rand(self.dim)
                    D_alpha = np.abs(C1 * self.alpha.astype(float) - X)
                    X1 = self.alpha.astype(float) - A1 * D_alpha

                    A2, C2 = 2 * a * np.random.rand(self.dim) - a, 2 * np.random.rand(self.dim)
                    D_beta = np.abs(C2 * self.beta.astype(float) - X)
                    X2 = self.beta.astype(float) - A2 * D_beta

                    A3, C3 = 2 * a * np.random.rand(self.dim) - a, 2 * np.random.rand(self.dim)
                    D_delta = np.abs(C3 * self.delta.astype(float) - X)
                    X3 = self.delta.astype(float) - A3 * D_delta

                    gwo_X_new = (X1 + X2 + X3) / 3

                    gwo_X_new_bin = smart_binary_conversion(
                        gwo_X_new, valid_indices, self.dim, self.network, leach_limit
                    )
                    gwo_X_new_bin = repair_solution(gwo_X_new_bin, valid_indices, self.network)
                    new_population.append(gwo_X_new_bin)

            else:
                # -------------------------------
                # Stage 2: WOA update
                # -------------------------------
                for i in range(self.num_agents):
                    X = population[i].astype(float)

                    r1, l, p = np.random.rand(), np.random.uniform(-1, 1), np.random.rand()
                    A = 2 * a * r1 - a
                    C = 2 * np.random.rand()

                    if p < 0.5:
                        if abs(A) < 1:
                            D = abs(C * self.gbest.astype(float) - X)
                            woa_X_new = self.gbest.astype(float) - A * D
                        else:
                            rand_sol = population[np.random.randint(self.num_agents)].astype(float)
                            D = abs(C * rand_sol - X)
                            woa_X_new = rand_sol - A * D
                    else:
                        dist = np.linalg.norm(self.gbest.astype(float) - X)
                        woa_X_new = dist * np.exp(0.1 * l) * np.cos(2 * np.pi * l) + self.gbest.astype(float)

                    woa_X_new_bin = smart_binary_conversion(
                        woa_X_new, valid_indices, self.dim, self.network, leach_limit
                    )
                    woa_X_new_bin = repair_solution(woa_X_new_bin, valid_indices, self.network)
                    new_population.append(woa_X_new_bin)

            # === Elitism injection: keep global best in the population ===
            if self.gbest is not None:
                # Evaluate fitness of new population to find the worst
                scores = []
                for sol in new_population:
                    self.network.reset_round_state()
                    for idx, bit in enumerate(sol):
                        if bit and self.network.nodes[idx].is_alive and \
                        self.network.nodes[idx].energy >= self.network.avg_energy():
                            node = self.network.nodes[idx]
                            node.is_ch = True
                            node.cluster_id = idx
                    # fit_val, _ = calculate_fitness(self.network, self.weights, return_all=True)
                    # scores.append(fit_val)

                    # use evaluate and count this evaluation as real
                    fit_val, _ = evaluate(self, sol, count_eval=True, return_all=True)
                    scores.append(fit_val)

                    self.network.reset_round_state()

                worst_idx = int(np.argmax(scores))  # worst has max fitness
                new_population[worst_idx] = self.gbest.copy()

            # Replace old population with updated one
            population = new_population

            # -------------------------------
            # Evaluate and update global best
            # -------------------------------
            best_score, best_sol = update_best_individuals(
                self, population, [(self.gbest_score, self.gbest)]
            )[0]

            self.alpha, self.alpha_score = best_sol.copy(), best_score
            self.gbest, self.gbest_score = best_sol.copy(), best_score

            # -------------------------------
            # Logging (dry run)
            # -------------------------------
            if best_sol is not None:
                self.network.reset_round_state()
                for idx, bit in enumerate(best_sol):
                    if bit and self.network.nodes[idx].is_alive and \
                       self.network.nodes[idx].energy >= self.network.avg_energy():
                        node = self.network.nodes[idx]
                        node.is_ch = True
                        node.cluster_id = idx

                self._form_clusters(dry_run=True)
                # fitness, subs = calculate_fitness(self.network, self.weights, return_all=True)
                fitness, subs = evaluate(self, best_sol, count_eval=False, return_all=True)
                with open(log_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([t, f"{fitness:.6f}"] + [f"{v:.4f}" for v in subs])
                self.network.reset_round_state()

            # -------------------------------
            # Convergence check
            # -------------------------------
            improvement = abs(prev_best_score - best_score)
            if improvement < self.convergence_threshold:
                self.stagnation_counter += 1
                if self.stagnation_counter >= self.max_stagnation:
                    # print(f"🏁 WGWO_S converged at iteration {t}")
                    break
            else:
                self.stagnation_counter = 0

            prev_best_score = best_score

            # if t % max(1, self.max_iters // 5) == 0:
            #     print(
            #         f"[Iter {t}] Hybrid staged best CHs: {np.sum(self.alpha)}, "
            #         f"Fitness: {self.alpha_score:.4f}, Improvement: {improvement:.6f}"
            #     )

        # accumulate optimize runtime for this call
        self.optimize_runtime += (time.time() - opt_start)

        return self.gbest
