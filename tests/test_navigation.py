"""Tests for mobile robot navigation system."""

import pytest
import numpy as np
from src.navigation import NavigationSystem
from src.planning import AStarPlanner, RRTStarPlanner
from src.control import PIDController, MPCController, RobotState
from src.environments import GridEnvironment, create_maze_environment
from src.utils import SafetyLimits, set_deterministic_seed


class TestEnvironment:
    """Test environment functionality."""
    
    def test_grid_environment_creation(self):
        """Test grid environment creation."""
        env = GridEnvironment(size=(10, 10))
        assert env.size == (10, 10)
        assert env.resolution == 0.1
        assert env.width_meters == 1.0
        assert env.height_meters == 1.0
        
    def test_position_free_check(self):
        """Test position free checking."""
        env = GridEnvironment(size=(10, 10))
        assert env.is_position_free(0.5, 0.5)  # Should be free
        assert not env.is_position_free(-1, 0.5)  # Out of bounds
        
    def test_maze_environment(self):
        """Test maze environment creation."""
        env = create_maze_environment(size=(10, 10))
        assert len(env.obstacles) > 0
        assert env.size == (10, 10)


class TestPathPlanning:
    """Test path planning algorithms."""
    
    def setup_method(self):
        """Setup test environment."""
        set_deterministic_seed(42)
        self.env = GridEnvironment(size=(10, 10))
        
    def test_astar_planning(self):
        """Test A* path planning."""
        planner = AStarPlanner(self.env)
        result = planner.plan_path((1.0, 1.0), (8.0, 8.0))
        
        assert result.success
        assert len(result.path) > 0
        assert result.path[0] == (1.0, 1.0)  # Start position
        assert result.path[-1] == (8.0, 8.0)  # Goal position
        
    def test_astar_no_path(self):
        """Test A* when no path exists."""
        # Create environment with wall blocking path
        env = GridEnvironment(size=(5, 5))
        for i in range(5):
            env.add_obstacle(type('Obstacle', (), {'position': (2, i), 'radius': 0.3})())
            
        planner = AStarPlanner(env)
        result = planner.plan_path((0.5, 2.0), (4.5, 2.0))
        
        assert not result.success
        assert len(result.path) == 0
        
    def test_rrt_star_planning(self):
        """Test RRT* path planning."""
        planner = RRTStarPlanner(self.env, max_iterations=100)
        result = planner.plan_path((1.0, 1.0), (8.0, 8.0))
        
        # RRT* might not always find path in limited iterations
        if result.success:
            assert len(result.path) > 0
            assert result.path[0] == (1.0, 1.0)
            assert result.path[-1] == (8.0, 8.0)


class TestControl:
    """Test control systems."""
    
    def setup_method(self):
        """Setup test environment."""
        set_deterministic_seed(42)
        self.safety_limits = SafetyLimits()
        
    def test_pid_controller(self):
        """Test PID controller."""
        controller = PIDController(safety_limits=self.safety_limits)
        
        current_state = RobotState(
            position=(0.0, 0.0),
            orientation=0.0,
            linear_velocity=(0.0, 0.0),
            angular_velocity=0.0,
            timestamp=0.0
        )
        
        target_state = RobotState(
            position=(1.0, 1.0),
            orientation=0.0,
            linear_velocity=(0.0, 0.0),
            angular_velocity=0.0,
            timestamp=0.0
        )
        
        command = controller.compute_control(current_state, target_state, 0.1)
        
        assert command.linear_velocity[0] > 0  # Should move towards target
        assert command.linear_velocity[1] > 0
        assert command.angular_velocity == 0.0
        
    def test_mpc_controller(self):
        """Test MPC controller."""
        controller = MPCController(safety_limits=self.safety_limits)
        
        current_state = RobotState(
            position=(0.0, 0.0),
            orientation=0.0,
            linear_velocity=(0.0, 0.0),
            angular_velocity=0.0,
            timestamp=0.0
        )
        
        target_state = RobotState(
            position=(1.0, 1.0),
            orientation=0.0,
            linear_velocity=(0.0, 0.0),
            angular_velocity=0.0,
            timestamp=0.0
        )
        
        command = controller.compute_control(current_state, target_state, 0.1)
        
        # MPC should produce some control output
        assert isinstance(command.linear_velocity, tuple)
        assert len(command.linear_velocity) == 2


class TestNavigationSystem:
    """Test navigation system integration."""
    
    def setup_method(self):
        """Setup test environment."""
        set_deterministic_seed(42)
        self.env = GridEnvironment(size=(10, 10))
        
    def test_navigation_system_creation(self):
        """Test navigation system creation."""
        planner = AStarPlanner(self.env)
        controller = PIDController()
        nav_system = NavigationSystem(self.env, planner, controller)
        
        assert nav_system.environment == self.env
        assert nav_system.planner == planner
        assert nav_system.controller == controller
        
    def test_simple_navigation(self):
        """Test simple navigation task."""
        planner = AStarPlanner(self.env)
        controller = PIDController()
        nav_system = NavigationSystem(self.env, planner, controller)
        
        # Set initial robot state
        nav_system.set_robot_state(RobotState(
            position=(1.0, 1.0),
            orientation=0.0,
            linear_velocity=(0.0, 0.0),
            angular_velocity=0.0,
            timestamp=0.0
        ))
        
        # Navigate to goal
        result = nav_system.navigate_to_goal((8.0, 8.0), max_time=5.0)
        
        # Should succeed in simple environment
        assert result.success
        assert result.path_length > 0
        assert result.execution_time > 0


class TestSafetyLimits:
    """Test safety limits."""
    
    def test_velocity_limits(self):
        """Test velocity limiting."""
        limits = SafetyLimits(max_velocity=1.0)
        
        velocity = np.array([2.0, 2.0])
        limited = limits.limit_velocity(velocity)
        
        assert np.linalg.norm(limited) <= 1.0
        
    def test_acceleration_limits(self):
        """Test acceleration limiting."""
        limits = SafetyLimits(max_acceleration=1.0)
        
        acceleration = np.array([2.0, 2.0])
        limited = limits.limit_acceleration(acceleration)
        
        assert np.linalg.norm(limited) <= 1.0


if __name__ == "__main__":
    pytest.main([__file__])
