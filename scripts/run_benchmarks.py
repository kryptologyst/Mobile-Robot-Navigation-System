#!/usr/bin/env python3
"""Run comprehensive benchmarks for mobile robot navigation."""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import BenchmarkSuite
from src.utils import set_deterministic_seed
from loguru import logger
import argparse


def main():
    """Run comprehensive benchmarks."""
    parser = argparse.ArgumentParser(description="Run mobile robot navigation benchmarks")
    parser.add_argument("--scenarios", nargs="+", default=None, 
                       help="Scenarios to test (default: all)")
    parser.add_argument("--runs", type=int, default=5,
                       help="Number of runs per scenario (default: 5)")
    parser.add_argument("--output", type=str, default="logs/benchmark_results.json",
                       help="Output file for results (default: logs/benchmark_results.json)")
    parser.add_argument("--planner", type=str, default="astar",
                       choices=["astar", "rrt_star"],
                       help="Path planner to test (default: astar)")
    parser.add_argument("--controller", type=str, default="pid",
                       choices=["pid", "mpc", "adaptive"],
                       help="Controller to test (default: pid)")
    
    args = parser.parse_args()
    
    logger.info("Starting comprehensive benchmark evaluation")
    
    # Set deterministic seed for reproducibility
    set_deterministic_seed(42)
    
    # Create benchmark suite
    benchmark = BenchmarkSuite()
    
    # Run evaluation
    logger.info(f"Testing {args.planner} planner with {args.controller} controller")
    logger.info(f"Scenarios: {args.scenarios or 'all'}")
    logger.info(f"Runs per scenario: {args.runs}")
    
    results = benchmark.evaluate_system(
        planner_type=args.planner,
        controller_type=args.controller,
        scenarios=args.scenarios,
        num_runs=args.runs
    )
    
    # Generate report
    logger.info("Generating evaluation report")
    report = benchmark.generate_report(args.output)
    
    # Print leaderboard
    benchmark.print_leaderboard()
    
    logger.success(f"Benchmark completed. Results saved to {args.output}")


if __name__ == "__main__":
    main()
