"""Path planning algorithms for mobile robot navigation."""

import heapq
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any, Set
from dataclasses import dataclass
from loguru import logger
import time

from ..environments import GridEnvironment
from ..utils import euclidean_distance, manhattan_distance, diagonal_distance


@dataclass
class PathPlanningResult:
    """Result of path planning operation."""
    path: List[Tuple[float, float]]
    success: bool
    planning_time: float
    path_length: float
    nodes_expanded: int
    algorithm: str


class PathPlanner(ABC):
    """Abstract base class for path planners."""
    
    def __init__(self, environment: GridEnvironment):
        """Initialize path planner.
        
        Args:
            environment: Grid environment for planning
        """
        self.environment = environment
        
    @abstractmethod
    def plan_path(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float]
    ) -> PathPlanningResult:
        """Plan path from start to goal.
        
        Args:
            start: Start position (x, y)
            goal: Goal position (x, y)
            
        Returns:
            Path planning result
        """
        pass


class AStarPlanner(PathPlanner):
    """A* path planning algorithm."""
    
    def __init__(
        self,
        environment: GridEnvironment,
        heuristic: str = "euclidean",
        diagonal_movement: bool = False
    ):
        """Initialize A* planner.
        
        Args:
            environment: Grid environment
            heuristic: Heuristic function ("euclidean", "manhattan", "diagonal")
            diagonal_movement: Whether to allow diagonal movement
        """
        super().__init__(environment)
        self.heuristic = heuristic
        self.diagonal_movement = diagonal_movement
        
        # Heuristic function mapping
        self.heuristic_funcs = {
            "euclidean": euclidean_distance,
            "manhattan": manhattan_distance,
            "diagonal": diagonal_distance
        }
        
        if heuristic not in self.heuristic_funcs:
            raise ValueError(f"Unknown heuristic: {heuristic}")
            
    def _heuristic(self, node: Tuple[int, int], goal: Tuple[int, int]) -> float:
        """Calculate heuristic cost.
        
        Args:
            node: Current node (grid coordinates)
            goal: Goal node (grid coordinates)
            
        Returns:
            Heuristic cost
        """
        # Convert grid coordinates to world coordinates
        node_world = self.environment.grid_to_world(node[0], node[1])
        goal_world = self.environment.grid_to_world(goal[0], goal[1])
        
        return self.heuristic_funcs[self.heuristic](node_world, goal_world)
        
    def plan_path(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float]
    ) -> PathPlanningResult:
        """Plan path using A* algorithm.
        
        Args:
            start: Start position (x, y)
            goal: Goal position (x, y)
            
        Returns:
            Path planning result
        """
        start_time = time.time()
        
        # Convert to grid coordinates
        start_grid = self.environment.world_to_grid(start[0], start[1])
        goal_grid = self.environment.world_to_grid(goal[0], goal[1])
        
        # Check if start and goal are valid
        if not self.environment.is_cell_free(start_grid[0], start_grid[1]):
            logger.warning(f"Start position {start} is not free")
            return PathPlanningResult([], False, 0.0, 0.0, 0, "astar")
            
        if not self.environment.is_cell_free(goal_grid[0], goal_grid[1]):
            logger.warning(f"Goal position {goal} is not free")
            return PathPlanningResult([], False, 0.0, 0.0, 0, "astar")
            
        # Initialize data structures
        open_list = []  # Priority queue: (f_cost, g_cost, node, parent)
        closed_set: Set[Tuple[int, int]] = set()
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {}
        g_costs: Dict[Tuple[int, int], float] = {}
        
        # Add start node
        g_cost = 0.0
        h_cost = self._heuristic(start_grid, goal_grid)
        f_cost = g_cost + h_cost
        
        heapq.heappush(open_list, (f_cost, g_cost, start_grid, None))
        g_costs[start_grid] = g_cost
        came_from[start_grid] = None
        
        nodes_expanded = 0
        
        while open_list:
            f_cost, g_cost, current, parent = heapq.heappop(open_list)
            
            # Skip if already processed
            if current in closed_set:
                continue
                
            closed_set.add(current)
            came_from[current] = parent
            nodes_expanded += 1
            
            # Check if goal reached
            if current == goal_grid:
                # Reconstruct path
                path = self._reconstruct_path(came_from, start_grid, goal_grid)
                planning_time = time.time() - start_time
                path_length = self._calculate_path_length(path)
                
                logger.info(f"A* planning completed: {len(path)} waypoints, "
                          f"{planning_time:.3f}s, {nodes_expanded} nodes expanded")
                
                return PathPlanningResult(
                    path=path,
                    success=True,
                    planning_time=planning_time,
                    path_length=path_length,
                    nodes_expanded=nodes_expanded,
                    algorithm="astar"
                )
                
            # Explore neighbors
            neighbors = self.environment.get_neighbors(
                current[0], current[1], diagonal=self.diagonal_movement
            )
            
            for neighbor in neighbors:
                if neighbor in closed_set:
                    continue
                    
                # Calculate movement cost
                if self.diagonal_movement and abs(neighbor[0] - current[0]) + abs(neighbor[1] - current[1]) == 2:
                    move_cost = np.sqrt(2)  # Diagonal movement
                else:
                    move_cost = 1.0  # Orthogonal movement
                    
                tentative_g_cost = g_cost + move_cost
                
                # Check if this path to neighbor is better
                if neighbor not in g_costs or tentative_g_cost < g_costs[neighbor]:
                    g_costs[neighbor] = tentative_g_cost
                    h_cost = self._heuristic(neighbor, goal_grid)
                    f_cost = tentative_g_cost + h_cost
                    
                    heapq.heappush(open_list, (f_cost, tentative_g_cost, neighbor, current))
                    
        # No path found
        planning_time = time.time() - start_time
        logger.warning(f"A* planning failed: no path found in {planning_time:.3f}s")
        
        return PathPlanningResult(
            path=[],
            success=False,
            planning_time=planning_time,
            path_length=0.0,
            nodes_expanded=nodes_expanded,
            algorithm="astar"
        )
        
    def _reconstruct_path(
        self,
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]],
        start: Tuple[int, int],
        goal: Tuple[int, int]
    ) -> List[Tuple[float, float]]:
        """Reconstruct path from came_from dictionary.
        
        Args:
            came_from: Parent mapping
            start: Start node
            goal: Goal node
            
        Returns:
            Path as list of world coordinates
        """
        path = []
        current = goal
        
        while current is not None:
            world_pos = self.environment.grid_to_world(current[0], current[1])
            path.append(world_pos)
            current = came_from[current]
            
        return path[::-1]  # Reverse to get start to goal
        
    def _calculate_path_length(self, path: List[Tuple[float, float]]) -> float:
        """Calculate total path length.
        
        Args:
            path: Path as list of coordinates
            
        Returns:
            Total path length
        """
        if len(path) < 2:
            return 0.0
            
        total_length = 0.0
        for i in range(1, len(path)):
            total_length += euclidean_distance(path[i-1], path[i])
            
        return total_length


class RRTStarPlanner(PathPlanner):
    """RRT* sampling-based path planning algorithm."""
    
    def __init__(
        self,
        environment: GridEnvironment,
        max_iterations: int = 1000,
        step_size: float = 0.5,
        goal_threshold: float = 0.5,
        rewire_radius: float = 1.0
    ):
        """Initialize RRT* planner.
        
        Args:
            environment: Grid environment
            max_iterations: Maximum number of iterations
            step_size: Step size for tree expansion
            goal_threshold: Distance threshold for goal connection
            rewire_radius: Radius for rewiring connections
        """
        super().__init__(environment)
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.goal_threshold = goal_threshold
        self.rewire_radius = rewire_radius
        
    def plan_path(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float]
    ) -> PathPlanningResult:
        """Plan path using RRT* algorithm.
        
        Args:
            start: Start position (x, y)
            goal: Goal position (x, y)
            
        Returns:
            Path planning result
        """
        start_time = time.time()
        
        # Check if start and goal are valid
        if not self.environment.is_position_free(start[0], start[1]):
            logger.warning(f"Start position {start} is not free")
            return PathPlanningResult([], False, 0.0, 0.0, 0, "rrt_star")
            
        if not self.environment.is_position_free(goal[0], goal[1]):
            logger.warning(f"Goal position {goal} is not free")
            return PathPlanningResult([], False, 0.0, 0.0, 0, "rrt_star")
            
        # Initialize tree
        tree_nodes: List[Tuple[float, float]] = [start]
        tree_parents: List[int] = [-1]  # -1 for root
        tree_costs: List[float] = [0.0]
        
        nodes_expanded = 0
        
        for iteration in range(self.max_iterations):
            # Sample random point
            if np.random.random() < 0.1:  # 10% chance to sample goal
                random_point = goal
            else:
                random_point = self._sample_random_point()
                
            # Find nearest node
            nearest_idx = self._find_nearest_node(random_point, tree_nodes)
            nearest_node = tree_nodes[nearest_idx]
            
            # Steer towards random point
            new_node = self._steer(nearest_node, random_point)
            
            # Check if path is collision-free
            if self._is_collision_free(nearest_node, new_node):
                # Find nodes within rewire radius
                nearby_indices = self._find_nearby_nodes(new_node, tree_nodes)
                
                # Choose best parent
                best_parent_idx = nearest_idx
                best_cost = tree_costs[nearest_idx] + euclidean_distance(nearest_node, new_node)
                
                for idx in nearby_indices:
                    if idx == nearest_idx:
                        continue
                        
                    cost = tree_costs[idx] + euclidean_distance(tree_nodes[idx], new_node)
                    if cost < best_cost and self._is_collision_free(tree_nodes[idx], new_node):
                        best_cost = cost
                        best_parent_idx = idx
                        
                # Add node to tree
                tree_nodes.append(new_node)
                tree_parents.append(best_parent_idx)
                tree_costs.append(best_cost)
                nodes_expanded += 1
                
                # Rewire nearby nodes
                for idx in nearby_indices:
                    if idx == best_parent_idx:
                        continue
                        
                    new_cost = best_cost + euclidean_distance(new_node, tree_nodes[idx])
                    if new_cost < tree_costs[idx] and self._is_collision_free(new_node, tree_nodes[idx]):
                        tree_parents[idx] = len(tree_nodes) - 1
                        tree_costs[idx] = new_cost
                        
                # Check if goal is reached
                if euclidean_distance(new_node, goal) < self.goal_threshold:
                    # Reconstruct path
                    path = self._reconstruct_rrt_path(
                        tree_nodes, tree_parents, len(tree_nodes) - 1
                    )
                    path.append(goal)
                    
                    planning_time = time.time() - start_time
                    path_length = self._calculate_path_length(path)
                    
                    logger.info(f"RRT* planning completed: {len(path)} waypoints, "
                              f"{planning_time:.3f}s, {nodes_expanded} nodes expanded")
                    
                    return PathPlanningResult(
                        path=path,
                        success=True,
                        planning_time=planning_time,
                        path_length=path_length,
                        nodes_expanded=nodes_expanded,
                        algorithm="rrt_star"
                    )
                    
        # No path found within iterations
        planning_time = time.time() - start_time
        logger.warning(f"RRT* planning failed: no path found in {planning_time:.3f}s")
        
        return PathPlanningResult(
            path=[],
            success=False,
            planning_time=planning_time,
            path_length=0.0,
            nodes_expanded=nodes_expanded,
            algorithm="rrt_star"
        )
        
    def _sample_random_point(self) -> Tuple[float, float]:
        """Sample random point in environment.
        
        Returns:
            Random point (x, y)
        """
        x = np.random.uniform(0, self.environment.width_meters)
        y = np.random.uniform(0, self.environment.height_meters)
        return (x, y)
        
    def _find_nearest_node(
        self,
        point: Tuple[float, float],
        tree_nodes: List[Tuple[float, float]]
    ) -> int:
        """Find nearest node in tree.
        
        Args:
            point: Query point
            tree_nodes: List of tree nodes
            
        Returns:
            Index of nearest node
        """
        distances = [euclidean_distance(point, node) for node in tree_nodes]
        return np.argmin(distances)
        
    def _steer(
        self,
        from_node: Tuple[float, float],
        to_node: Tuple[float, float]
    ) -> Tuple[float, float]:
        """Steer from one node towards another.
        
        Args:
            from_node: Starting node
            to_node: Target node
            
        Returns:
            New node position
        """
        distance = euclidean_distance(from_node, to_node)
        if distance <= self.step_size:
            return to_node
            
        # Interpolate
        ratio = self.step_size / distance
        dx = to_node[0] - from_node[0]
        dy = to_node[1] - from_node[1]
        
        return (from_node[0] + ratio * dx, from_node[1] + ratio * dy)
        
    def _is_collision_free(
        self,
        from_node: Tuple[float, float],
        to_node: Tuple[float, float]
    ) -> bool:
        """Check if path between nodes is collision-free.
        
        Args:
            from_node: Starting node
            to_node: Ending node
            
        Returns:
            True if path is collision-free
        """
        # Sample points along the line
        distance = euclidean_distance(from_node, to_node)
        num_samples = int(distance / self.environment.resolution) + 1
        
        for i in range(num_samples + 1):
            ratio = i / num_samples if num_samples > 0 else 0
            x = from_node[0] + ratio * (to_node[0] - from_node[0])
            y = from_node[1] + ratio * (to_node[1] - from_node[1])
            
            if not self.environment.is_position_free(x, y):
                return False
                
        return True
        
    def _find_nearby_nodes(
        self,
        point: Tuple[float, float],
        tree_nodes: List[Tuple[float, float]]
    ) -> List[int]:
        """Find nodes within rewire radius.
        
        Args:
            point: Query point
            tree_nodes: List of tree nodes
            
        Returns:
            List of nearby node indices
        """
        nearby_indices = []
        for i, node in enumerate(tree_nodes):
            if euclidean_distance(point, node) <= self.rewire_radius:
                nearby_indices.append(i)
        return nearby_indices
        
    def _reconstruct_rrt_path(
        self,
        tree_nodes: List[Tuple[float, float]],
        tree_parents: List[int],
        goal_idx: int
    ) -> List[Tuple[float, float]]:
        """Reconstruct path from RRT tree.
        
        Args:
            tree_nodes: List of tree nodes
            tree_parents: Parent indices
            goal_idx: Goal node index
            
        Returns:
            Path from start to goal
        """
        path = []
        current_idx = goal_idx
        
        while current_idx != -1:
            path.append(tree_nodes[current_idx])
            current_idx = tree_parents[current_idx]
            
        return path[::-1]  # Reverse to get start to goal
        
    def _calculate_path_length(self, path: List[Tuple[float, float]]) -> float:
        """Calculate total path length.
        
        Args:
            path: Path as list of coordinates
            
        Returns:
            Total path length
        """
        if len(path) < 2:
            return 0.0
            
        total_length = 0.0
        for i in range(1, len(path)):
            total_length += euclidean_distance(path[i-1], path[i])
            
        return total_length


def create_planner(
    planner_type: str,
    environment: GridEnvironment,
    **kwargs
) -> PathPlanner:
    """Create path planner instance.
    
    Args:
        planner_type: Type of planner ("astar", "rrt_star")
        environment: Grid environment
        **kwargs: Additional planner parameters
        
    Returns:
        Path planner instance
    """
    if planner_type == "astar":
        return AStarPlanner(environment, **kwargs)
    elif planner_type == "rrt_star":
        return RRTStarPlanner(environment, **kwargs)
    else:
        raise ValueError(f"Unknown planner type: {planner_type}")
