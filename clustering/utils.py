# File: clustering/utils.py

import numpy as np
from config import Config
from fitness.calculate_fitness import calculate_fitness

def get_valid_indices(nodes, avg_energy):
    """Return indices of alive nodes with energy ≥ avg_energy."""
    return [i for i, node in enumerate(nodes) if node.is_alive and node.energy >= avg_energy]

def smart_binary_conversion(X_new, valid_indices, dim, network, leach_limit):
    """Sigmoid-based binary conversion using valid CH indices."""
    if not valid_indices:
        return fallback_solution(network, dim)
    
    # probabilistically pick the top max_chs candidates
    probs = 1 / (1 + np.exp(-np.clip(X_new, -500, 500)))
    valid_probs = [(i, probs[i]) for i in valid_indices]
    valid_probs.sort(key=lambda x: x[1], reverse=True)
    max_chs = min(leach_limit, len(valid_indices))

    sol = np.zeros(dim, dtype=int)
    selected_count = 0

    if valid_probs:
        sol[valid_probs[0][0]] = 1
        selected_count = 1

    for i, prob in valid_probs[1:]:
        if selected_count >= max_chs:
            break
        if np.random.rand() < prob:
            sol[i] = 1
            selected_count += 1

    return sol

def repair_solution(sol, valid_indices, network):
    """Ensure that CHs are valid and at least one exists."""
    for i, bit in enumerate(sol):
        if bit and i not in valid_indices:
            sol[i] = 0

    if np.sum(sol) == 0:
        if valid_indices:
            selected = np.random.choice(valid_indices)
            sol[selected] = 1
        else:
            sol = fallback_solution(network, len(sol))
    return sol

def fallback_solution(network, dim):
    """Return binary vector with a single emergency CH (highest energy node)."""
    sol = np.zeros(dim, dtype=int)
    alive_nodes = [i for i, node in enumerate(network.nodes) if node.is_alive]
    if alive_nodes:
        best_node = max(alive_nodes, key=lambda i: network.nodes[i].energy)
        sol[best_node] = 1
    return sol

def initialize_population(dim, num_individuals, valid_indices, leach_limit):
    """Initialize population with LEACH-like constraints.

    Args:
        dim (int): Problem dimension (number of nodes).
        num_individuals (int): Population size (wolves/whales/etc.).
        valid_indices (List[int]): CH-eligible node indices.
        leach_limit (int): Max number of CHs allowed.

    Returns:
        List[np.ndarray]: List of binary solutions.
    """
    population = []
    
    for _ in range(num_individuals):
        sol = np.zeros(dim, dtype=int)
        
        if valid_indices:
            max_chs = min(leach_limit, len(valid_indices))
            num_chs = np.random.randint(1, max_chs + 1)
            selected = np.random.choice(valid_indices, size=num_chs, replace=False)
            sol[selected] = 1
        
        population.append(sol)

    return population

def evaluate(obj, solution, count_eval=True, return_all=False):
    """
    Evaluate fitness of a solution for optimizer object `obj`.

    Parameters:
        obj: optimizer instance (has .network, .weights, ._form_clusters, etc.)
        solution: binary solution vector
        count_eval: if True, increment obj.fitness_calls (default True)
        return_all: if True, return (fitness, subs) like calculate_fitness(..., return_all=True)

    Returns:
        fitness (float) or (fitness, subscores) depending on return_all
    """
    # ensure counter exists
    if not hasattr(obj, "fitness_calls"):
        obj.fitness_calls = 0

    # Reset network state
    obj.network.reset_round_state()

    # Apply solution checks (same logic as before)
    avg_energy = obj.network.avg_energy()
    ch_count = 0

    for i, bit in enumerate(solution):
        node = obj.network.nodes[i]
        if bit and node.is_alive and node.energy >= avg_energy:
            node.is_ch = True
            node.cluster_id = node.id
            ch_count += 1

    # Emergency fallback: ensure at least one CH
    if ch_count == 0:
        alive_nodes = [node for node in obj.network.nodes if node.is_alive]
        if alive_nodes:
            best_node = max(alive_nodes, key=lambda n: n.energy)
            best_node.is_ch = True
            best_node.cluster_id = best_node.id

    # form clusters in dry-run mode (do not modify persistent state)
    obj._form_clusters(dry_run=True)

    # Count this evaluation only if requested
    if count_eval:
        obj.fitness_calls += 1

    # Call the real fitness function
    result = calculate_fitness(obj.network, obj.weights, return_all=return_all)

    # Reset network to clean state
    obj.network.reset_round_state()

    return result

def apply_solution(self, solution):
    """Apply solution similar to GWO with proper fallback."""
    # Reset all nodes
    for node in self.network.nodes:
        node.is_ch = False
        node.cluster_id = None
    
    # Apply CHs with validation
    avg_energy = self.network.avg_energy()
    ch_assigned = False
    
    for i, bit in enumerate(solution):
        node = self.network.nodes[i]
        if bit and node.is_alive and node.energy >= avg_energy:
            node.is_ch = True
            node.cluster_id = node.id
            ch_assigned = True
    
    # Emergency fallback (same as GWO)
    if not ch_assigned:
        alive_nodes = [node for node in self.network.nodes if node.is_alive]
        if alive_nodes:
            best_node = max(alive_nodes, key=lambda n: n.energy)
            best_node.is_ch = True
            best_node.cluster_id = best_node.id
            print(f"⚠️  Emergency CH assignment: Node {best_node.id}")
    
    self._form_clusters()

def initialize_best_individual(obj, population):
    """
    Evaluate all individuals, return sorted list (by fitness ascending).

    Parameters:
        obj: optimization class (WOA, GWO, etc.)
        population (List[np.ndarray]): binary population

    Returns:
        List[Tuple[fitness, index, solution]]: sorted by fitness ascending
    """
    fitness_list = []
    for i, sol in enumerate(population):
        score = evaluate(obj, sol)
        fitness_list.append((score, i, sol))

    fitness_list.sort(key=lambda x: x[0])
    return fitness_list

def apply_elitism(population, elite_solutions):
    """
    Apply elitism by inserting elite solutions at the beginning of the population.
    
    This mimics GWO behavior where alpha, beta, delta are preserved in new population.

    Args:
        population (List[np.ndarray]): List of candidate binary solutions
        elite_solutions (List[np.ndarray or None]): List of top elite individuals 
                                                    (e.g., [alpha, beta, delta])

    Returns:
        None (modifies population in-place)
    """
    for i, elite in enumerate(elite_solutions):
        if elite is not None and i < len(population):
            population[i] = elite.copy()

def update_best_individuals(self, population, current_bests):
    """
    Compare current population with elite solutions and update if better.

    Args:
        population: list of binary solutions
        current_bests: list of (score, solution) pairs (e.g., [(alpha_score, alpha), ...])

    Returns:
        updated: list of (new_score, new_solution)
    """
    fitness_list = []
    for i in range(len(population)):
        score = evaluate(self, population[i])
        fitness_list.append((score, i, population[i]))

    fitness_list.sort(key=lambda x: x[0])
    
    updated = []
    for i in range(len(current_bests)):
        if i < len(fitness_list) and fitness_list[i][0] < current_bests[i][0]:
            updated.append((fitness_list[i][0], fitness_list[i][2]))
        else:
            updated.append((current_bests[i][0], current_bests[i][1].copy()))
    
    return updated

def evaluate_verbose(self, solution, algo_name=""):
    """
    Print detailed evaluation of the best solution for a given clustering algorithm.
    """
    apply_solution(self, solution)
    fitness, (y1, y2, y3, y4, y5, y6, y7) = calculate_fitness(
        self.network, self.weights, return_all=True
    )

    print(f"\n✅ [Round {self.network.round}] Best {algo_name} solution:")
    print(f"Total fitness = {fitness:.4f}")
    print(f"y1 (CH ratio)           = {y1:.4f}")
    print(f"y2 (energy ratio)       = {y2:.4f}")
    print(f"y3 (intra quality)      = {y3:.4f}")
    print(f"y4 (CH-to-BS)           = {y4:.4f}")
    print(f"y5 (intra distance)     = {y5:.4f}")
    print(f"y6 (inter distance)     = {y6:.4f}")
    print(f"y7 (load imbalance)     = {y7:.4f}")
