"""Interactive demo application for mobile robot navigation."""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Tuple, Dict, Any
import time

from src.navigation import NavigationSystem
from src.planning import AStarPlanner, RRTStarPlanner
from src.control import PIDController, MPCController
from src.environments import GridEnvironment, create_maze_environment, create_cluttered_environment
from src.evaluation import BenchmarkSuite
from src.utils import SafetyLimits, set_deterministic_seed


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Mobile Robot Navigation Demo",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Mobile Robot Navigation System")
    st.markdown("Interactive demonstration of path planning and control algorithms")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Set deterministic seed
    set_deterministic_seed(42)
    
    # Environment selection
    env_type = st.sidebar.selectbox(
        "Environment Type",
        ["Simple Grid", "Maze", "Cluttered"]
    )
    
    # Algorithm selection
    planner_type = st.sidebar.selectbox(
        "Path Planner",
        ["astar", "rrt_star"]
    )
    
    controller_type = st.sidebar.selectbox(
        "Controller",
        ["pid", "mpc"]
    )
    
    # Safety parameters
    st.sidebar.subheader("Safety Parameters")
    max_velocity = st.sidebar.slider("Max Velocity (m/s)", 0.5, 3.0, 2.0)
    max_acceleration = st.sidebar.slider("Max Acceleration (m/s²)", 0.5, 2.0, 1.0)
    
    # Create environment
    if env_type == "Simple Grid":
        environment = GridEnvironment(size=(20, 20))
    elif env_type == "Maze":
        environment = create_maze_environment(size=(20, 20))
    elif env_type == "Cluttered":
        environment = create_cluttered_environment(size=(20, 20))
    
    # Create navigation system
    safety_limits = SafetyLimits(
        max_velocity=max_velocity,
        max_acceleration=max_acceleration
    )
    
    if planner_type == "astar":
        planner = AStarPlanner(environment)
    else:
        planner = RRTStarPlanner(environment)
        
    if controller_type == "pid":
        controller = PIDController(safety_limits=safety_limits)
    else:
        controller = MPCController(safety_limits=safety_limits)
        
    nav_system = NavigationSystem(environment, planner, controller, safety_limits)
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Navigation Demo", "📊 Performance Analysis", "🔬 Algorithm Comparison", "📈 Evaluation Results"])
    
    with tab1:
        navigation_demo(nav_system, environment)
        
    with tab2:
        performance_analysis(nav_system, environment)
        
    with tab3:
        algorithm_comparison()
        
    with tab4:
        evaluation_results()


def navigation_demo(nav_system: NavigationSystem, environment: GridEnvironment):
    """Navigation demonstration tab."""
    st.header("🎯 Interactive Navigation Demo")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create interactive plot
        fig = create_environment_plot(environment)
        
        # Add start/goal selection
        st.subheader("Set Navigation Parameters")
        
        col_start, col_goal = st.columns(2)
        
        with col_start:
            start_x = st.number_input("Start X", 0.0, environment.width_meters, 1.0)
            start_y = st.number_input("Start Y", 0.0, environment.height_meters, 1.0)
            
        with col_goal:
            goal_x = st.number_input("Goal X", 0.0, environment.width_meters, 18.0)
            goal_y = st.number_input("Goal Y", 0.0, environment.height_meters, 18.0)
            
        start_pos = (start_x, start_y)
        goal_pos = (goal_x, goal_y)
        
        # Navigation controls
        if st.button("🚀 Start Navigation", type="primary"):
            with st.spinner("Planning and executing path..."):
                # Plan and execute path
                result = nav_system.navigate_to_goal(goal_pos, start_pos)
                
                # Display results
                if result.success:
                    st.success(f"✅ Navigation completed successfully!")
                    st.write(f"**Path Length:** {result.path_length:.2f} m")
                    st.write(f"**Execution Time:** {result.execution_time:.2f} s")
                    st.write(f"**Tracking Error:** {result.tracking_error:.3f} m")
                    st.write(f"**Control Effort:** {result.control_effort:.2f}")
                else:
                    st.error("❌ Navigation failed!")
                    st.write(f"**Collision Count:** {result.collision_count}")
                    
                # Update plot with path
                fig = create_navigation_plot(environment, result.path, start_pos, goal_pos)
                
        # Display plot
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        # Real-time metrics
        st.subheader("📊 Real-time Metrics")
        
        metrics = nav_system.get_performance_metrics()
        
        col_metric1, col_metric2 = st.columns(2)
        
        with col_metric1:
            st.metric("Tracking Error", f"{metrics['avg_tracking_error']:.3f} m")
            st.metric("Path Length", f"{metrics['path_length']:.2f} m")
            
        with col_metric2:
            st.metric("Control Effort", f"{metrics['total_control_effort']:.2f}")
            st.metric("Collision Count", f"{metrics['collision_count']}")
            
        # Robot state
        st.subheader("🤖 Robot State")
        robot_state = nav_system.get_robot_state()
        
        st.write(f"**Position:** ({robot_state.position[0]:.2f}, {robot_state.position[1]:.2f})")
        st.write(f"**Velocity:** ({robot_state.linear_velocity[0]:.2f}, {robot_state.linear_velocity[1]:.2f})")
        st.write(f"**Orientation:** {robot_state.orientation:.2f} rad")


def performance_analysis(nav_system: NavigationSystem, environment: GridEnvironment):
    """Performance analysis tab."""
    st.header("📊 Performance Analysis")
    
    # Run multiple navigation tests
    if st.button("🔄 Run Performance Test"):
        with st.spinner("Running performance analysis..."):
            results = []
            
            # Test different start/goal pairs
            test_cases = [
                ((1, 1), (18, 18)),
                ((5, 5), (15, 15)),
                ((10, 1), (10, 18)),
                ((1, 10), (18, 10))
            ]
            
            for i, (start, goal) in enumerate(test_cases):
                result = nav_system.navigate_to_goal(goal, start)
                results.append({
                    "test_case": i + 1,
                    "start": start,
                    "goal": goal,
                    "success": result.success,
                    "path_length": result.path_length,
                    "execution_time": result.execution_time,
                    "tracking_error": result.tracking_error,
                    "control_effort": result.control_effort
                })
                
            # Display results
            st.subheader("Test Results")
            
            # Success rate
            success_rate = sum(1 for r in results if r["success"]) / len(results)
            st.metric("Success Rate", f"{success_rate:.1%}")
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                avg_time = np.mean([r["execution_time"] for r in results])
                st.metric("Avg Execution Time", f"{avg_time:.2f} s")
                
            with col2:
                avg_error = np.mean([r["tracking_error"] for r in results])
                st.metric("Avg Tracking Error", f"{avg_error:.3f} m")
                
            with col3:
                avg_length = np.mean([r["path_length"] for r in results])
                st.metric("Avg Path Length", f"{avg_length:.2f} m")
                
            with col4:
                avg_effort = np.mean([r["control_effort"] for r in results])
                st.metric("Avg Control Effort", f"{avg_effort:.2f}")
                
            # Detailed results table
            st.subheader("Detailed Results")
            st.dataframe(results, use_container_width=True)
            
            # Performance plots
            st.subheader("Performance Visualization")
            
            # Execution time vs path length
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=[r["path_length"] for r in results],
                y=[r["execution_time"] for r in results],
                mode='markers',
                marker=dict(size=10, color=[r["tracking_error"] for r in results], 
                           colorscale='Viridis', showscale=True),
                text=[f"Test {r['test_case']}" for r in results],
                hovertemplate="Path Length: %{x:.2f}m<br>Execution Time: %{y:.2f}s<br>Tracking Error: %{marker.color:.3f}m"
            ))
            fig1.update_layout(
                title="Execution Time vs Path Length",
                xaxis_title="Path Length (m)",
                yaxis_title="Execution Time (s)"
            )
            st.plotly_chart(fig1, use_container_width=True)


def algorithm_comparison():
    """Algorithm comparison tab."""
    st.header("🔬 Algorithm Comparison")
    
    if st.button("⚡ Run Algorithm Comparison"):
        with st.spinner("Comparing algorithms..."):
            # Create benchmark suite
            benchmark = BenchmarkSuite()
            
            # Compare different algorithm combinations
            algorithms = [
                ("astar", "pid"),
                ("astar", "mpc"),
                ("rrt_star", "pid"),
                ("rrt_star", "mpc")
            ]
            
            all_results = []
            
            for planner_type, controller_type in algorithms:
                st.write(f"Testing {planner_type.upper()} + {controller_type.upper()}")
                results = benchmark.evaluate_system(
                    planner_type=planner_type,
                    controller_type=controller_type,
                    scenarios=["simple_navigation", "maze_navigation"],
                    num_runs=3
                )
                all_results.extend(results)
                
            # Generate comparison report
            report = benchmark.generate_report()
            
            # Display comparison results
            st.subheader("Algorithm Performance Comparison")
            
            algorithm_stats = report["algorithm_comparison"]
            
            # Create comparison table
            comparison_data = []
            for algo_name, stats in algorithm_stats.items():
                comparison_data.append({
                    "Algorithm": algo_name,
                    "Success Rate": f"{stats['success_rate']:.1%}",
                    "Avg Planning Time": f"{stats['avg_planning_time']:.3f} s",
                    "Avg Execution Time": f"{stats['avg_execution_time']:.2f} s",
                    "Avg Path Length": f"{stats['avg_path_length']:.2f} m",
                    "Avg Tracking Error": f"{stats['avg_tracking_error']:.3f} m"
                })
                
            st.dataframe(comparison_data, use_container_width=True)
            
            # Performance radar chart
            st.subheader("Performance Radar Chart")
            
            # Prepare data for radar chart
            categories = ["Success Rate", "Speed", "Efficiency", "Accuracy"]
            
            fig = go.Figure()
            
            for algo_name, stats in algorithm_stats.items():
                values = [
                    stats['success_rate'] * 100,  # Convert to percentage
                    max(0, 100 - stats['avg_execution_time'] * 10),  # Speed (inverted time)
                    max(0, 100 - stats['avg_path_length'] * 5),  # Efficiency (inverted path length)
                    max(0, 100 - stats['avg_tracking_error'] * 1000)  # Accuracy (inverted error)
                ]
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=categories,
                    fill='toself',
                    name=algo_name,
                    line=dict(width=2)
                ))
                
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )),
                showlegend=True,
                title="Algorithm Performance Comparison"
            )
            
            st.plotly_chart(fig, use_container_width=True)


def evaluation_results():
    """Evaluation results tab."""
    st.header("📈 Comprehensive Evaluation Results")
    
    if st.button("🏆 Run Full Evaluation Suite"):
        with st.spinner("Running comprehensive evaluation..."):
            benchmark = BenchmarkSuite()
            
            # Run evaluation on all scenarios
            results = benchmark.evaluate_system(
                planner_type="astar",
                controller_type="pid",
                scenarios=None,  # All scenarios
                num_runs=5
            )
            
            # Generate and display report
            report = benchmark.generate_report()
            
            # Summary statistics
            st.subheader("📊 Summary Statistics")
            summary = report["summary"]
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Runs", summary["total_runs"])
                st.metric("Success Rate", f"{summary['success_rate']:.1%}")
                
            with col2:
                st.metric("Avg Planning Time", f"{summary['avg_planning_time']:.3f} s")
                st.metric("Avg Execution Time", f"{summary['avg_execution_time']:.2f} s")
                
            with col3:
                st.metric("Avg Path Length", f"{summary['avg_path_length']:.2f} m")
                st.metric("Avg Tracking Error", f"{summary['avg_tracking_error']:.3f} m")
                
            with col4:
                st.metric("Avg Collision Count", f"{summary['avg_collision_count']:.1f}")
                st.metric("Avg Control Effort", f"{summary['avg_control_effort']:.2f}")
                
            # Scenario performance
            st.subheader("🎯 Scenario Performance")
            scenario_stats = report["scenario_stats"]
            
            scenario_data = []
            for scenario_name, stats in scenario_stats.items():
                scenario_data.append({
                    "Scenario": scenario_name,
                    "Description": stats["description"],
                    "Runs": stats["runs"],
                    "Success Rate": f"{stats['success_rate']:.1%}",
                    "Avg Planning Time": f"{stats['avg_planning_time']:.3f} s",
                    "Avg Execution Time": f"{stats['avg_execution_time']:.2f} s",
                    "Avg Path Length": f"{stats['avg_path_length']:.2f} m",
                    "Avg Tracking Error": f"{stats['avg_tracking_error']:.3f} m"
                })
                
            st.dataframe(scenario_data, use_container_width=True)
            
            # Performance trends
            st.subheader("📈 Performance Trends")
            
            # Create performance trend plot
            fig = go.Figure()
            
            # Add trend lines for different metrics
            scenarios = list(scenario_stats.keys())
            success_rates = [scenario_stats[s]["success_rate"] for s in scenarios]
            execution_times = [scenario_stats[s]["avg_execution_time"] for s in scenarios]
            
            fig.add_trace(go.Scatter(
                x=scenarios,
                y=success_rates,
                mode='lines+markers',
                name='Success Rate',
                yaxis='y',
                line=dict(color='green', width=3)
            ))
            
            fig.add_trace(go.Scatter(
                x=scenarios,
                y=execution_times,
                mode='lines+markers',
                name='Execution Time',
                yaxis='y2',
                line=dict(color='blue', width=3)
            ))
            
            fig.update_layout(
                title="Performance Trends Across Scenarios",
                xaxis_title="Scenario",
                yaxis=dict(title="Success Rate", side="left"),
                yaxis2=dict(title="Execution Time (s)", side="right", overlaying="y"),
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)


def create_environment_plot(environment: GridEnvironment) -> go.Figure:
    """Create environment visualization plot."""
    fig = go.Figure()
    
    # Add obstacles
    for obstacle in environment.obstacles:
        fig.add_trace(go.Scatter(
            x=[obstacle.position[0]],
            y=[obstacle.position[1]],
            mode='markers',
            marker=dict(
                size=obstacle.radius * 20,
                color='red',
                symbol='circle'
            ),
            name='Obstacle',
            showlegend=False
        ))
        
    # Set layout
    fig.update_layout(
        title="Environment Map",
        xaxis_title="X Position (m)",
        yaxis_title="Y Position (m)",
        xaxis=dict(range=[0, environment.width_meters]),
        yaxis=dict(range=[0, environment.height_meters]),
        width=600,
        height=500
    )
    
    return fig


def create_navigation_plot(
    environment: GridEnvironment,
    path: List[Tuple[float, float]],
    start: Tuple[float, float],
    goal: Tuple[float, float]
) -> go.Figure:
    """Create navigation visualization plot."""
    fig = create_environment_plot(environment)
    
    # Add path
    if path:
        path_x, path_y = zip(*path)
        fig.add_trace(go.Scatter(
            x=path_x,
            y=path_y,
            mode='lines+markers',
            line=dict(color='blue', width=3),
            marker=dict(size=6),
            name='Planned Path'
        ))
        
    # Add start and goal
    fig.add_trace(go.Scatter(
        x=[start[0]],
        y=[start[1]],
        mode='markers',
        marker=dict(size=15, color='green', symbol='star'),
        name='Start'
    ))
    
    fig.add_trace(go.Scatter(
        x=[goal[0]],
        y=[goal[1]],
        mode='markers',
        marker=dict(size=15, color='orange', symbol='star'),
        name='Goal'
    ))
    
    return fig


if __name__ == "__main__":
    main()
