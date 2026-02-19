"""Environment simulation for mobile robot navigation."""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from loguru import logger


@dataclass
class Obstacle:
    """Represents an obstacle in the environment."""
    position: Tuple[float, float]
    radius: float
    obstacle_type: str = "static"  # static, dynamic


class GridEnvironment:
    """Grid-based environment for mobile robot navigation."""
    
    def __init__(
        self,
        size: Tuple[int, int] = (20, 20),
        resolution: float = 0.1,
        obstacles: Optional[List[Obstacle]] = None
    ):
        """Initialize grid environment.
        
        Args:
            size: Grid size (width, height) in cells
            resolution: Grid resolution in meters per cell
            obstacles: List of obstacles in the environment
        """
        self.size = size
        self.resolution = resolution
        self.width_cells, self.height_cells = size
        self.width_meters = self.width_cells * resolution
        self.height_meters = self.height_cells * resolution
        
        # Initialize grid (0 = free, 1 = occupied)
        self.grid = np.zeros(size, dtype=np.int8)
        
        # Add obstacles
        self.obstacles = obstacles or []
        self._add_obstacles_to_grid()
        
        logger.info(f"Created grid environment: {size} cells, {resolution}m resolution")
        
    def _add_obstacles_to_grid(self) -> None:
        """Add obstacles to the grid."""
        for obstacle in self.obstacles:
            self._add_obstacle_to_grid(obstacle)
            
    def _add_obstacle_to_grid(self, obstacle: Obstacle) -> None:
        """Add a single obstacle to the grid.
        
        Args:
            obstacle: Obstacle to add
        """
        x, y = obstacle.position
        radius_cells = int(obstacle.radius / self.resolution)
        
        # Convert world coordinates to grid coordinates
        grid_x = int(x / self.resolution)
        grid_y = int(y / self.resolution)
        
        # Mark cells within obstacle radius as occupied
        for dx in range(-radius_cells, radius_cells + 1):
            for dy in range(-radius_cells, radius_cells + 1):
                cell_x = grid_x + dx
                cell_y = grid_y + dy
                
                # Check bounds
                if 0 <= cell_x < self.width_cells and 0 <= cell_y < self.height_cells:
                    # Check if within circular obstacle
                    if dx*dx + dy*dy <= radius_cells*radius_cells:
                        self.grid[cell_x, cell_y] = 1
                        
    def is_cell_free(self, x: int, y: int) -> bool:
        """Check if a grid cell is free.
        
        Args:
            x: Grid x coordinate
            y: Grid y coordinate
            
        Returns:
            True if cell is free, False if occupied
        """
        if not (0 <= x < self.width_cells and 0 <= y < self.height_cells):
            return False
        return self.grid[x, y] == 0
        
    def is_position_free(self, x: float, y: float) -> bool:
        """Check if a world position is free.
        
        Args:
            x: World x coordinate
            y: World y coordinate
            
        Returns:
            True if position is free, False if occupied
        """
        grid_x = int(x / self.resolution)
        grid_y = int(y / self.resolution)
        return self.is_cell_free(grid_x, grid_y)
        
    def get_neighbors(self, x: int, y: int, diagonal: bool = False) -> List[Tuple[int, int]]:
        """Get free neighboring cells.
        
        Args:
            x: Grid x coordinate
            y: Grid y coordinate
            diagonal: Whether to include diagonal neighbors
            
        Returns:
            List of free neighboring cell coordinates
        """
        neighbors = []
        
        # 4-connected neighbors
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        # 8-connected neighbors
        if diagonal:
            directions.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
            
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if self.is_cell_free(nx, ny):
                neighbors.append((nx, ny))
                
        return neighbors
        
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid coordinates.
        
        Args:
            x: World x coordinate
            y: World y coordinate
            
        Returns:
            Grid coordinates (x, y)
        """
        grid_x = int(x / self.resolution)
        grid_y = int(y / self.resolution)
        return grid_x, grid_y
        
    def grid_to_world(self, x: int, y: int) -> Tuple[float, float]:
        """Convert grid coordinates to world coordinates.
        
        Args:
            x: Grid x coordinate
            y: Grid y coordinate
            
        Returns:
            World coordinates (x, y)
        """
        world_x = x * self.resolution
        world_y = y * self.resolution
        return world_x, world_y
        
    def add_obstacle(self, obstacle: Obstacle) -> None:
        """Add obstacle to environment.
        
        Args:
            obstacle: Obstacle to add
        """
        self.obstacles.append(obstacle)
        self._add_obstacle_to_grid(obstacle)
        logger.info(f"Added obstacle at {obstacle.position} with radius {obstacle.radius}")
        
    def remove_obstacle(self, position: Tuple[float, float]) -> None:
        """Remove obstacle from environment.
        
        Args:
            position: Position of obstacle to remove
        """
        # Find and remove obstacle
        for i, obstacle in enumerate(self.obstacles):
            if obstacle.position == position:
                del self.obstacles[i]
                # Rebuild grid
                self.grid = np.zeros(self.size, dtype=np.int8)
                self._add_obstacles_to_grid()
                logger.info(f"Removed obstacle at {position}")
                return
                
    def get_environment_info(self) -> Dict[str, Any]:
        """Get environment information.
        
        Returns:
            Dictionary with environment information
        """
        return {
            "size": self.size,
            "resolution": self.resolution,
            "width_meters": self.width_meters,
            "height_meters": self.height_meters,
            "num_obstacles": len(self.obstacles),
            "free_cells": np.sum(self.grid == 0),
            "occupied_cells": np.sum(self.grid == 1)
        }


def create_maze_environment(size: Tuple[int, int] = (20, 20)) -> GridEnvironment:
    """Create a maze-like environment.
    
    Args:
        size: Environment size
        
    Returns:
        Grid environment with maze obstacles
    """
    obstacles = []
    
    # Create walls
    width, height = size
    
    # Outer walls
    for i in range(width):
        obstacles.append(Obstacle((i, 0), 0.5))
        obstacles.append(Obstacle((i, height-1), 0.5))
    for i in range(height):
        obstacles.append(Obstacle((0, i), 0.5))
        obstacles.append(Obstacle((width-1, i), 0.5))
        
    # Inner maze structure
    maze_pattern = [
        (5, 5), (6, 5), (7, 5), (8, 5),
        (5, 10), (6, 10), (7, 10), (8, 10),
        (10, 3), (10, 4), (10, 5), (10, 6),
        (15, 8), (15, 9), (15, 10), (15, 11)
    ]
    
    for x, y in maze_pattern:
        obstacles.append(Obstacle((x, y), 0.5))
        
    return GridEnvironment(size=size, obstacles=obstacles)


def create_cluttered_environment(size: Tuple[int, int] = (20, 20)) -> GridEnvironment:
    """Create a cluttered environment with random obstacles.
    
    Args:
        size: Environment size
        
    Returns:
        Grid environment with random obstacles
    """
    obstacles = []
    width, height = size
    
    # Add random obstacles
    np.random.seed(42)  # For reproducibility
    num_obstacles = 15
    
    for _ in range(num_obstacles):
        x = np.random.uniform(1, width-1)
        y = np.random.uniform(1, height-1)
        radius = np.random.uniform(0.3, 0.8)
        obstacles.append(Obstacle((x, y), radius))
        
    return GridEnvironment(size=size, obstacles=obstacles)
