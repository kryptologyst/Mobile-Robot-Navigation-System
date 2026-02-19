"""Main navigation system integrating planning and control."""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from loguru import logger
import time

from .planning import PathPlanner, AStarPlanner, RRTStarPlanner, PathPlanningResult
from .control import Controller, PIDController, MPCController, RobotState, ControlCommand
from .environments import GridEnvironment
from .utils import SafetyLimits, Timer


@dataclass
class NavigationResult:
    """Result of navigation operation."""
    success: bool
    path: List[Tuple[float, float]]
    execution_time: float
    path_length: float
    tracking_error: float
    collision_count: int
    planning_time: float
    control_effort: float


class NavigationSystem:
    """Main navigation system integrating path planning and control."""
    
    def __init__(
        self,
        environment: GridEnvironment,
        planner: Optional[PathPlanner] = None,
        controller: Optional[Controller] = None,
        safety_limits: Optional[SafetyLimits] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize navigation system.
        
        Args:
            environment: Grid environment for navigation
            planner: Path planner instance
            controller: Controller instance
            safety_limits: Safety limits for motion control
            config: Configuration dictionary
        """
        self.environment = environment
        self.config = config or {}
        
        # Initialize components
        self.planner = planner or AStarPlanner(environment)
        self.controller = controller or PIDController()
        self.safety_limits = safety_limits or SafetyLimits()
        
        # Navigation state
        self.current_path: List[Tuple[float, float]] = []
        self.path_index = 0
        self.is_navigating = False
        self.robot_state = RobotState(
            position=(0.0, 0.0),
            orientation=0.0,
            linear_velocity=(0.0, 0.0),
            angular_velocity=0.0,
            timestamp=time.time()
        )
        
        # Performance tracking
        self.tracking_errors: List[float] = []
        self.control_efforts: List[float] = []
        self.collision_count = 0
        
        logger.info("Initialized navigation system")
        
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
        with Timer("Path Planning"):
            result = self.planner.plan_path(start, goal)
            
        if result.success:
            self.current_path = result.path
            self.path_index = 0
            logger.info(f"Path planned successfully: {len(result.path)} waypoints, "
                      f"length={result.path_length:.2f}m")
        else:
            logger.warning("Path planning failed")
            
        return result
        
    def execute_path(
        self,
        path: Optional[List[Tuple[float, float]]] = None,
        dt: float = 0.1,
        max_time: float = 60.0
    ) -> NavigationResult:
        """Execute planned path.
        
        Args:
            path: Path to execute (uses current path if None)
            dt: Control timestep
            max_time: Maximum execution time
            
        Returns:
            Navigation execution result
        """
        if path is not None:
            self.current_path = path
            self.path_index = 0
            
        if not self.current_path:
            logger.error("No path to execute")
            return NavigationResult(
                success=False,
                path=[],
                execution_time=0.0,
                path_length=0.0,
                tracking_error=0.0,
                collision_count=0,
                planning_time=0.0,
                control_effort=0.0
            )
            
        self.is_navigating = True
        start_time = time.time()
        
        # Reset performance tracking
        self.tracking_errors = []
        self.control_efforts = []
        self.collision_count = 0
        
        logger.info(f"Starting path execution: {len(self.current_path)} waypoints")
        
        while self.is_navigating and (time.time() - start_time) < max_time:
            # Check if path completed
            if self.path_index >= len(self.current_path):
                self.is_navigating = False
                break
                
            # Get current target
            target_position = self.current_path[self.path_index]
            
            # Create target state
            target_state = RobotState(
                position=target_position,
                orientation=0.0,  # Assume no orientation control for now
                linear_velocity=(0.0, 0.0),
                angular_velocity=0.0,
                timestamp=time.time()
            )
            
            # Compute control command
            command = self.controller.compute_control(
                self.robot_state,
                target_state,
                dt
            )
            
            # Track control effort
            control_magnitude = np.linalg.norm(command.linear_velocity)
            self.control_efforts.append(control_magnitude)
            
            # Update robot state (simple integration)
            self._update_robot_state(command, dt)
            
            # Check for collisions
            if self._check_collision():
                self.collision_count += 1
                logger.warning(f"Collision detected at {self.robot_state.position}")
                
            # Calculate tracking error
            tracking_error = np.linalg.norm(
                np.array(target_position) - np.array(self.robot_state.position)
            )
            self.tracking_errors.append(tracking_error)
            
            # Check if reached current waypoint
            if tracking_error < 0.2:  # 20cm threshold
                self.path_index += 1
                logger.debug(f"Reached waypoint {self.path_index}/{len(self.current_path)}")
                
            # Safety check
            if self.collision_count > 5:
                logger.error("Too many collisions, stopping navigation")
                self.is_navigating = False
                break
                
        execution_time = time.time() - start_time
        success = self.path_index >= len(self.current_path) and self.collision_count == 0
        
        # Calculate final metrics
        avg_tracking_error = np.mean(self.tracking_errors) if self.tracking_errors else 0.0
        total_control_effort = np.sum(self.control_efforts) if self.control_efforts else 0.0
        path_length = self._calculate_path_length(self.current_path)
        
        result = NavigationResult(
            success=success,
            path=self.current_path,
            execution_time=execution_time,
            path_length=path_length,
            tracking_error=avg_tracking_error,
            collision_count=self.collision_count,
            planning_time=0.0,  # Not tracked in execution
            control_effort=total_control_effort
        )
        
        logger.info(f"Navigation completed: success={success}, "
                  f"time={execution_time:.2f}s, error={avg_tracking_error:.3f}m")
        
        return result
        
    def navigate_to_goal(
        self,
        goal: Tuple[float, float],
        start: Optional[Tuple[float, float]] = None,
        dt: float = 0.1,
        max_time: float = 60.0
    ) -> NavigationResult:
        """Navigate to goal position (plan + execute).
        
        Args:
            goal: Goal position (x, y)
            start: Start position (uses current position if None)
            dt: Control timestep
            max_time: Maximum execution time
            
        Returns:
            Complete navigation result
        """
        start_pos = start or self.robot_state.position
        
        # Plan path
        planning_result = self.plan_path(start_pos, goal)
        
        if not planning_result.success:
            return NavigationResult(
                success=False,
                path=[],
                execution_time=0.0,
                path_length=0.0,
                tracking_error=0.0,
                collision_count=0,
                planning_time=planning_result.planning_time,
                control_effort=0.0
            )
            
        # Execute path
        execution_result = self.execute_path(dt=dt, max_time=max_time)
        
        # Combine results
        return NavigationResult(
            success=execution_result.success,
            path=execution_result.path,
            execution_time=execution_result.execution_time,
            path_length=execution_result.path_length,
            tracking_error=execution_result.tracking_error,
            collision_count=execution_result.collision_count,
            planning_time=planning_result.planning_time,
            control_effort=execution_result.control_effort
        )
        
    def stop_navigation(self) -> None:
        """Stop current navigation."""
        self.is_navigating = False
        logger.info("Navigation stopped")
        
    def set_robot_state(self, state: RobotState) -> None:
        """Set current robot state.
        
        Args:
            state: Robot state
        """
        self.robot_state = state
        logger.debug(f"Updated robot state: {state.position}")
        
    def get_robot_state(self) -> RobotState:
        """Get current robot state.
        
        Returns:
            Current robot state
        """
        return self.robot_state
        
    def _update_robot_state(self, command: ControlCommand, dt: float) -> None:
        """Update robot state based on control command.
        
        Args:
            command: Control command
            dt: Time step
        """
        # Simple kinematic model: integrate velocity to get position
        new_position = (
            self.robot_state.position[0] + command.linear_velocity[0] * dt,
            self.robot_state.position[1] + command.linear_velocity[1] * dt
        )
        
        # Update orientation (simple integration)
        new_orientation = self.robot_state.orientation + command.angular_velocity * dt
        
        # Update state
        self.robot_state = RobotState(
            position=new_position,
            orientation=new_orientation,
            linear_velocity=command.linear_velocity,
            angular_velocity=command.angular_velocity,
            timestamp=time.time()
        )
        
    def _check_collision(self) -> bool:
        """Check if robot is in collision.
        
        Returns:
            True if robot is colliding
        """
        return not self.environment.is_position_free(
            self.robot_state.position[0],
            self.robot_state.position[1]
        )
        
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
            p1 = np.array(path[i-1])
            p2 = np.array(path[i])
            total_length += np.linalg.norm(p2 - p1)
            
        return total_length
        
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics.
        
        Returns:
            Dictionary of performance metrics
        """
        return {
            "avg_tracking_error": np.mean(self.tracking_errors) if self.tracking_errors else 0.0,
            "max_tracking_error": np.max(self.tracking_errors) if self.tracking_errors else 0.0,
            "total_control_effort": np.sum(self.control_efforts) if self.control_efforts else 0.0,
            "collision_count": self.collision_count,
            "path_length": self._calculate_path_length(self.current_path),
            "is_navigating": self.is_navigating
        }
