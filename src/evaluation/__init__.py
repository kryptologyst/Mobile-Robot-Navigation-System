"""Evaluation framework for mobile robot navigation."""

import numpy as np
import time
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from loguru import logger
import json
from pathlib import Path

from .navigation import NavigationSystem, NavigationResult
from .planning import PathPlanner, AStarPlanner, RRTStarPlanner
from .control import Controller, PIDController, MPCController
from .environments import GridEnvironment, create_maze_environment, create_cluttered_environment
from .utils import SafetyLimits


@dataclass
class EvaluationScenario:
    """Evaluation scenario definition."""
    name: str
    environment: GridEnvironment
    start: Tuple[float, float]
    goal: Tuple[float, float]
    description: str


@dataclass
class EvaluationResult:
    """Result of evaluation run."""
    scenario_name: str
    planner_type: str
    controller_type: str
    success: bool
    planning_time: float
    execution_time: float
    path_length: float
    tracking_error: float
    collision_count: int
    control_effort: float
    total_time: float


class BenchmarkSuite:
    """Comprehensive benchmark suite for navigation systems."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize benchmark suite.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.results: List[EvaluationResult] = []
        
        # Create evaluation scenarios
        self.scenarios = self._create_scenarios()
        
        logger.info(f"Initialized benchmark suite with {len(self.scenarios)} scenarios")
        
    def _create_scenarios(self) -> List[EvaluationScenario]:
        """Create evaluation scenarios.
        
        Returns:
            List of evaluation scenarios
        """
        scenarios = []
        
        # Simple navigation scenario
        simple_env = GridEnvironment(size=(10, 10))
        scenarios.append(EvaluationScenario(
            name="simple_navigation",
            environment=simple_env,
            start=(1.0, 1.0),
            goal=(8.0, 8.0),
            description="Simple navigation in open environment"
        ))
        
        # Maze navigation
        maze_env = create_maze_environment(size=(20, 20))
        scenarios.append(EvaluationScenario(
            name="maze_navigation",
            environment=maze_env,
            start=(1.0, 1.0),
            goal=(18.0, 18.0),
            description="Navigation through maze environment"
        ))
        
        # Cluttered environment
        cluttered_env = create_cluttered_environment(size=(20, 20))
        scenarios.append(EvaluationScenario(
            name="cluttered_navigation",
            environment=cluttered_env,
            start=(1.0, 1.0),
            goal=(18.0, 18.0),
            description="Navigation in cluttered environment"
        ))
        
        # Narrow corridor
        corridor_env = GridEnvironment(size=(15, 5))
        # Add walls to create narrow corridor
        for i in range(15):
            corridor_env.add_obstacle(type('Obstacle', (), {'position': (i, 1), 'radius': 0.3})())
            corridor_env.add_obstacle(type('Obstacle', (), {'position': (i, 3), 'radius': 0.3})())
            
        scenarios.append(EvaluationScenario(
            name="narrow_corridor",
            environment=corridor_env,
            start=(1.0, 2.0),
            goal=(13.0, 2.0),
            description="Navigation through narrow corridor"
        ))
        
        return scenarios
        
    def evaluate_system(
        self,
        planner_type: str = "astar",
        controller_type: str = "pid",
        scenarios: Optional[List[str]] = None,
        num_runs: int = 5
    ) -> List[EvaluationResult]:
        """Evaluate navigation system.
        
        Args:
            planner_type: Type of planner ("astar", "rrt_star")
            controller_type: Type of controller ("pid", "mpc", "adaptive")
            scenarios: List of scenario names to evaluate
            num_runs: Number of runs per scenario
            
        Returns:
            List of evaluation results
        """
        if scenarios is None:
            scenarios = [s.name for s in self.scenarios]
            
        logger.info(f"Starting evaluation: planner={planner_type}, "
                   f"controller={controller_type}, scenarios={scenarios}")
        
        results = []
        
        for scenario_name in scenarios:
            scenario = next(s for s in self.scenarios if s.name == scenario_name)
            
            logger.info(f"Evaluating scenario: {scenario_name}")
            
            for run in range(num_runs):
                logger.info(f"Run {run + 1}/{num_runs}")
                
                # Create fresh navigation system for each run
                nav_system = self._create_navigation_system(
                    scenario.environment,
                    planner_type,
                    controller_type
                )
                
                # Run evaluation
                result = self._run_single_evaluation(
                    nav_system,
                    scenario,
                    planner_type,
                    controller_type
                )
                
                results.append(result)
                
                # Log result
                logger.info(f"Result: success={result.success}, "
                          f"time={result.total_time:.2f}s, "
                          f"error={result.tracking_error:.3f}m")
                          
        self.results.extend(results)
        logger.info(f"Evaluation completed: {len(results)} runs")
        
        return results
        
    def _create_navigation_system(
        self,
        environment: GridEnvironment,
        planner_type: str,
        controller_type: str
    ) -> NavigationSystem:
        """Create navigation system with specified components.
        
        Args:
            environment: Grid environment
            planner_type: Type of planner
            controller_type: Type of controller
            
        Returns:
            Navigation system instance
        """
        # Create planner
        if planner_type == "astar":
            planner = AStarPlanner(environment)
        elif planner_type == "rrt_star":
            planner = RRTStarPlanner(environment)
        else:
            raise ValueError(f"Unknown planner type: {planner_type}")
            
        # Create controller
        safety_limits = SafetyLimits()
        if controller_type == "pid":
            controller = PIDController(safety_limits=safety_limits)
        elif controller_type == "mpc":
            controller = MPCController(safety_limits=safety_limits)
        elif controller_type == "adaptive":
            from .control import AdaptiveController
            controller = AdaptiveController(safety_limits=safety_limits)
        else:
            raise ValueError(f"Unknown controller type: {controller_type}")
            
        return NavigationSystem(environment, planner, controller, safety_limits)
        
    def _run_single_evaluation(
        self,
        nav_system: NavigationSystem,
        scenario: EvaluationScenario,
        planner_type: str,
        controller_type: str
    ) -> EvaluationResult:
        """Run single evaluation.
        
        Args:
            nav_system: Navigation system
            scenario: Evaluation scenario
            planner_type: Type of planner
            controller_type: Type of controller
            
        Returns:
            Evaluation result
        """
        start_time = time.time()
        
        # Set robot initial state
        from .control import RobotState
        nav_system.set_robot_state(RobotState(
            position=scenario.start,
            orientation=0.0,
            linear_velocity=(0.0, 0.0),
            angular_velocity=0.0,
            timestamp=time.time()
        ))
        
        # Navigate to goal
        nav_result = nav_system.navigate_to_goal(
            scenario.goal,
            max_time=30.0  # 30 second timeout
        )
        
        total_time = time.time() - start_time
        
        return EvaluationResult(
            scenario_name=scenario.name,
            planner_type=planner_type,
            controller_type=controller_type,
            success=nav_result.success,
            planning_time=nav_result.planning_time,
            execution_time=nav_result.execution_time,
            path_length=nav_result.path_length,
            tracking_error=nav_result.tracking_error,
            collision_count=nav_result.collision_count,
            control_effort=nav_result.control_effort,
            total_time=total_time
        )
        
    def generate_report(self, output_file: Optional[str] = None) -> Dict[str, Any]:
        """Generate evaluation report.
        
        Args:
            output_file: Optional output file path
            
        Returns:
            Report dictionary
        """
        if not self.results:
            logger.warning("No results to generate report")
            return {}
            
        # Calculate statistics
        report = {
            "summary": self._calculate_summary_stats(),
            "scenario_stats": self._calculate_scenario_stats(),
            "algorithm_comparison": self._calculate_algorithm_comparison(),
            "detailed_results": [self._result_to_dict(r) for r in self.results]
        }
        
        # Save to file if specified
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
                
            logger.info(f"Report saved to {output_path}")
            
        return report
        
    def _calculate_summary_stats(self) -> Dict[str, Any]:
        """Calculate summary statistics.
        
        Returns:
            Summary statistics dictionary
        """
        if not self.results:
            return {}
            
        success_rate = sum(1 for r in self.results if r.success) / len(self.results)
        
        return {
            "total_runs": len(self.results),
            "success_rate": success_rate,
            "avg_planning_time": np.mean([r.planning_time for r in self.results]),
            "avg_execution_time": np.mean([r.execution_time for r in self.results]),
            "avg_path_length": np.mean([r.path_length for r in self.results]),
            "avg_tracking_error": np.mean([r.tracking_error for r in self.results]),
            "avg_collision_count": np.mean([r.collision_count for r in self.results]),
            "avg_control_effort": np.mean([r.control_effort for r in self.results])
        }
        
    def _calculate_scenario_stats(self) -> Dict[str, Dict[str, Any]]:
        """Calculate statistics per scenario.
        
        Returns:
            Scenario statistics dictionary
        """
        scenario_stats = {}
        
        for scenario in self.scenarios:
            scenario_results = [r for r in self.results if r.scenario_name == scenario.name]
            
            if not scenario_results:
                continue
                
            success_rate = sum(1 for r in scenario_results if r.success) / len(scenario_results)
            
            scenario_stats[scenario.name] = {
                "description": scenario.description,
                "runs": len(scenario_results),
                "success_rate": success_rate,
                "avg_planning_time": np.mean([r.planning_time for r in scenario_results]),
                "avg_execution_time": np.mean([r.execution_time for r in scenario_results]),
                "avg_path_length": np.mean([r.path_length for r in scenario_results]),
                "avg_tracking_error": np.mean([r.tracking_error for r in scenario_results]),
                "avg_collision_count": np.mean([r.collision_count for r in scenario_results])
            }
            
        return scenario_stats
        
    def _calculate_algorithm_comparison(self) -> Dict[str, Dict[str, Any]]:
        """Calculate algorithm comparison statistics.
        
        Returns:
            Algorithm comparison dictionary
        """
        algorithm_stats = {}
        
        # Group by planner-controller combination
        combinations = set((r.planner_type, r.controller_type) for r in self.results)
        
        for planner_type, controller_type in combinations:
            combo_results = [
                r for r in self.results 
                if r.planner_type == planner_type and r.controller_type == controller_type
            ]
            
            if not combo_results:
                continue
                
            combo_name = f"{planner_type}_{controller_type}"
            success_rate = sum(1 for r in combo_results if r.success) / len(combo_results)
            
            algorithm_stats[combo_name] = {
                "planner": planner_type,
                "controller": controller_type,
                "runs": len(combo_results),
                "success_rate": success_rate,
                "avg_planning_time": np.mean([r.planning_time for r in combo_results]),
                "avg_execution_time": np.mean([r.execution_time for r in combo_results]),
                "avg_path_length": np.mean([r.path_length for r in combo_results]),
                "avg_tracking_error": np.mean([r.tracking_error for r in combo_results]),
                "avg_collision_count": np.mean([r.collision_count for r in combo_results])
            }
            
        return algorithm_stats
        
    def _result_to_dict(self, result: EvaluationResult) -> Dict[str, Any]:
        """Convert result to dictionary.
        
        Args:
            result: Evaluation result
            
        Returns:
            Result dictionary
        """
        return {
            "scenario_name": result.scenario_name,
            "planner_type": result.planner_type,
            "controller_type": result.controller_type,
            "success": result.success,
            "planning_time": result.planning_time,
            "execution_time": result.execution_time,
            "path_length": result.path_length,
            "tracking_error": result.tracking_error,
            "collision_count": result.collision_count,
            "control_effort": result.control_effort,
            "total_time": result.total_time
        }
        
    def print_leaderboard(self) -> None:
        """Print evaluation leaderboard."""
        if not self.results:
            logger.warning("No results to display")
            return
            
        print("\n" + "="*80)
        print("MOBILE ROBOT NAVIGATION EVALUATION LEADERBOARD")
        print("="*80)
        
        # Overall success rate
        success_rate = sum(1 for r in self.results if r.success) / len(self.results)
        print(f"\nOverall Success Rate: {success_rate:.1%}")
        
        # Algorithm comparison
        print("\nAlgorithm Performance:")
        print("-" * 50)
        
        algorithm_stats = self._calculate_algorithm_comparison()
        sorted_algorithms = sorted(
            algorithm_stats.items(),
            key=lambda x: x[1]["success_rate"],
            reverse=True
        )
        
        for combo_name, stats in sorted_algorithms:
            print(f"{combo_name:20} | Success: {stats['success_rate']:6.1%} | "
                  f"Time: {stats['avg_execution_time']:6.2f}s | "
                  f"Error: {stats['avg_tracking_error']:6.3f}m")
                  
        # Scenario performance
        print("\nScenario Performance:")
        print("-" * 50)
        
        scenario_stats = self._calculate_scenario_stats()
        for scenario_name, stats in scenario_stats.items():
            print(f"{scenario_name:20} | Success: {stats['success_rate']:6.1%} | "
                  f"Runs: {stats['runs']:3d} | "
                  f"Error: {stats['avg_tracking_error']:6.3f}m")
                  
        print("\n" + "="*80)
