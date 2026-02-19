#!/usr/bin/env python3
"""Quick demo script for mobile robot navigation."""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.navigation import NavigationSystem
from src.planning import AStarPlanner
from src.control import PIDController
from src.environments import create_maze_environment
from src.utils import SafetyLimits, set_deterministic_seed
from loguru import logger


def main():
    """Run quick navigation demo."""
    logger.info("Starting mobile robot navigation demo")
    
    # Set deterministic seed for reproducibility
    set_deterministic_seed(42)
    
    # Create environment
    environment = create_maze_environment(size=(15, 15))
    logger.info("Created maze environment")
    
    # Create navigation system
    planner = AStarPlanner(environment, heuristic="euclidean")
    controller = PIDController(safety_limits=SafetyLimits())
    nav_system = NavigationSystem(environment, planner, controller)
    
    # Set robot initial position
    from src.control import RobotState
    import time
    nav_system.set_robot_state(RobotState(
        position=(1.0, 1.0),
        orientation=0.0,
        linear_velocity=(0.0, 0.0),
        angular_velocity=0.0,
        timestamp=time.time()
    ))
    
    # Navigate to goal
    start_pos = (1.0, 1.0)
    goal_pos = (13.0, 13.0)
    
    logger.info(f"Navigating from {start_pos} to {goal_pos}")
    
    result = nav_system.navigate_to_goal(goal_pos, start_pos)
    
    # Display results
    if result.success:
        logger.success(f"Navigation completed successfully!")
        logger.info(f"Path length: {result.path_length:.2f} m")
        logger.info(f"Execution time: {result.execution_time:.2f} s")
        logger.info(f"Tracking error: {result.tracking_error:.3f} m")
        logger.info(f"Control effort: {result.control_effort:.2f}")
    else:
        logger.error("Navigation failed!")
        logger.info(f"Collision count: {result.collision_count}")
        
    # Print final robot state
    final_state = nav_system.get_robot_state()
    logger.info(f"Final robot position: {final_state.position}")
    
    logger.info("Demo completed")


if __name__ == "__main__":
    main()
