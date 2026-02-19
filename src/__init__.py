"""Mobile Robot Navigation System - A modern, research-grade navigation framework."""

__version__ = "1.0.0"
__author__ = "Mobile Robot Navigation Team"
__email__ = "contact@mobilerobotnav.com"

from .navigation import NavigationSystem
from .planning import AStarPlanner, RRTStarPlanner, PathPlanner
from .control import PIDController, MPCController, Controller, RobotState, ControlCommand
from .environments import GridEnvironment, create_maze_environment, create_cluttered_environment
from .evaluation import BenchmarkSuite, EvaluationScenario, EvaluationResult
from .utils import SafetyLimits, set_deterministic_seed, get_device

__all__ = [
    # Core navigation
    "NavigationSystem",
    
    # Planning algorithms
    "PathPlanner",
    "AStarPlanner", 
    "RRTStarPlanner",
    
    # Control systems
    "Controller",
    "PIDController",
    "MPCController",
    "RobotState",
    "ControlCommand",
    
    # Environments
    "GridEnvironment",
    "create_maze_environment",
    "create_cluttered_environment",
    
    # Evaluation
    "BenchmarkSuite",
    "EvaluationScenario",
    "EvaluationResult",
    
    # Utilities
    "SafetyLimits",
    "set_deterministic_seed",
    "get_device",
]
