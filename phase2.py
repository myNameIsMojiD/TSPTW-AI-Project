"""
phase2.py - Phase 2 (Mandatory - 30 Points): Constraint Satisfaction (CSP) Search
=================================================================================
Objective:
    Overcome the Greedy Trap by formulating tour construction as a Constraint
    Satisfaction Problem (CSP) using:
      1. Chronological Backtracking Search
      2. Forward Checking (1-step look-ahead pruning)
      3. MRV / Minimum Slack variable/value ordering heuristic

Acceptance Criteria:
    - Outperform Phase 1 Greedy-C on both datasets.
    - Failure Rate < 15% on `050_medium` and < 50% on `050_hard` within the fixed CPU time limit.
"""

import time
import argparse
from typing import List, Set
from utils import (
    TSPTWInstance,
    load_dataset,
    evaluate_solver_on_dataset,
    DEFAULT_TIME_LIMIT,
)


def forward_check(
    instance: TSPTWInstance,
    current_node: int,
    current_time: float,
    unvisited: Set[int],
) -> bool:
    """
    Forward Checking (Look-Ahead Pruning):
    Verifies that from `current_node` at `current_time`, EVERY remaining unvisited
    customer k can still be reached directly before its deadline u_k:
        current_time + d(current_node, k) <= u_k

    If even a single unvisited customer k violates this condition, no valid completion
    of the current partial path can ever exist, so this branch MUST be pruned immediately.

    Args:
        instance: TSPTWInstance object.
        current_node: Last visited node ID.
        current_time: Service start time at `current_node`.
        unvisited: Set of unvisited customer node IDs.

    Returns:
        True if all unvisited customers remain directly reachable; False if a dead-end is detected.
    """
    dist = instance.dist_matrix
    windows = instance.time_windows
    depot_due = windows[0][1]
    eps = 1e-9

    # If a remaining customer cannot be reached even by travelling directly
    # from the current node, visiting other customers first cannot help
    # (Euclidean distances obey the triangle inequality).
    for customer in unvisited:
        arrival = current_time + dist[current_node][customer]
        ready_time, due_date = windows[customer]
        if arrival > due_date + eps:
            return False

        # Also make sure that after the earliest possible service at this
        # customer, a return to the depot is still possible.  Any detour via
        # additional customers can only make this return later.
        earliest_service = max(ready_time, arrival)
        earliest_return = earliest_service + dist[customer][0]
        if earliest_return > depot_due + eps:
            return False

    return True


def order_candidates_mrv(
    instance: TSPTWInstance,
    current_node: int,
    current_time: float,
    unvisited: Set[int],
) -> List[int]:
    """
    Minimum Remaining Values (MRV) / Slack-Based Branch Ordering:
    Filters reachable unvisited customers (current_time + d(current_node, k) <= u_k)
    and sorts them in ascending order of remaining time slack:
        Slack(k) = u_k - max(l_k, current_time + d(current_node, k))
    (Tip: breaking ties by travel time d(current_node, k) or due date u_k avoids
     unnecessary long jumps across the map.)

    Ordering tightest-slack nodes first ensures urgent deadlines are satisfied
    before they expire and causes inevitable failures to occur higher in the search tree.

    Args:
        instance: TSPTWInstance object.
        current_node: Current node ID.
        current_time: Service start time at `current_node`.
        unvisited: Set of unvisited customer node IDs.

    Returns:
        Ordered list of feasible next customer node IDs to branch on.
    """
    dist = instance.dist_matrix
    windows = instance.time_windows
    candidates = []

    for customer in unvisited:
        arrival = current_time + dist[current_node][customer]
        ready_time, due_date = windows[customer]
        if arrival <= due_date + 1e-9:
            service_start = max(ready_time, arrival)
            slack = due_date - service_start
            travel_time = dist[current_node][customer]
            # Smallest slack first (most urgent customer); use travel time,
            # due date, and node ID as deterministic tie-breakers.
            candidates.append((slack, travel_time, due_date, customer))

    candidates.sort()
    return [item[3] for item in candidates]


def solve_csp_backtracking(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    use_fc: bool = True,
    use_mrv: bool = True,
) -> List[int]:
    """
    Finds a feasible TSPTW tour using Backtracking Search enhanced with
    Forward Checking and MRV ordering.

    Note: The boolean flags `use_fc` and `use_mrv` are intentionally exposed so that
    Phase 4 (`ablation.py`) can systematically toggle each component on and off!

    Args:
        instance: TSPTWInstance object.
        time_limit: Maximum CPU time allowed (in seconds).
        use_fc: If True, apply `forward_check` before recursing into a branch.
        use_mrv: If True, order candidate branches using `order_candidates_mrv`.

    Returns:
        A valid tour [0, c_1, ..., c_n, 0] if found within `time_limit`,
        otherwise an empty list [] (indicating failure/timeout).
    """
    start_time = time.process_time()

    dist = instance.dist_matrix
    windows = instance.time_windows
    eps = 1e-9

    # A route is built one customer at a time.  The path and unvisited set are
    # updated before recursion and restored on backtracking.
    path = [0]
    unvisited = set(range(1, instance.num_nodes))

    # Respect the CPU budget even for a zero/negative limit.
    if time_limit <= 0:
        return []

    def search(current_node: int, current_time: float, remaining: Set[int]):
        if time.process_time() - start_time >= time_limit:
            return None

        # All customers have been visited: the final leg back to the depot
        # must also satisfy the depot's due date.
        if not remaining:
            return_due = windows[0][1]
            if current_time + dist[current_node][0] <= return_due + eps:
                return path + [0]
            return None

        # Generate only customers that can still be reached before closing.
        if use_mrv:
            candidates = order_candidates_mrv(
                instance, current_node, current_time, remaining
            )
        else:
            candidates = []
            for customer in remaining:
                arrival = current_time + dist[current_node][customer]
                if arrival <= windows[customer][1] + eps:
                    candidates.append(customer)
            candidates.sort(key=lambda customer: (dist[current_node][customer], customer))

        for next_node in candidates:
            if time.process_time() - start_time >= time_limit:
                break

            arrival = current_time + dist[current_node][next_node]
            next_time = max(windows[next_node][0], arrival)
            next_remaining = remaining - {next_node}

            # Forward checking prunes branches that already make a remaining
            # deadline or the eventual depot return impossible.
            if use_fc and not forward_check(
                instance, next_node, next_time, next_remaining
            ):
                continue

            path.append(next_node)
            result = search(next_node, next_time, next_remaining)
            if result is not None:
                return result
            path.pop()

        return None

    result = search(0, windows[0][0], unvisited)
    return result if result is not None else []


def main():
    parser = argparse.ArgumentParser(description="Phase 2: CSP Backtracking + FC + MRV for TSPTW")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of datasets")
    parser.add_argument("--time_limit", type=float, default=DEFAULT_TIME_LIMIT, help="CPU time limit per instance")
    args = parser.parse_args()

    for split in ["050_medium", "050_hard"]:
        dataset_path = f"{args.data_dir}/{split}"
        instances = load_dataset(dataset_path)
        metrics = evaluate_solver_on_dataset(
            solve_csp_backtracking,
            instances,
            time_limit=args.time_limit,
            use_fc=True,
            use_mrv=True,
        )
        print(f"=== Phase 2 (CSP + FC + MRV) Results on {split} ===")
        print(f"  Feasible Tours : {metrics['feasible_count']}/{metrics['total_instances']}")
        print(f"  Failure Rate   : {metrics['failure_rate']:.2f}%")
        print(f"  Average Cost   : {metrics['avg_cost']}")
        print(f"  Gap to LKH3    : {metrics['avg_gap']}%")
        print(f"  Avg CPU Time   : {metrics['avg_time']:.4f}s\n")


if __name__ == "__main__":
    main()
