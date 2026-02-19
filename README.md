# Mobile Robot Navigation System

Research-grade mobile robot navigation system featuring advanced path planning algorithms, robust control systems, and comprehensive evaluation frameworks.

## Project Overview

This project implements a complete mobile robot navigation pipeline including:

- **Path Planning**: A*, RRT*, lattice planners with collision checking
- **Control Systems**: PID, MPC, adaptive control with safety limits
- **Sensor Simulation**: LiDAR, IMU, wheel odometry with sensor fusion
- **Evaluation**: Comprehensive metrics and benchmarking tools
- **Visualization**: Interactive demos and real-time visualization

## Quick Start

### Prerequisites

- Python 3.10+
- ROS 2 Humble (optional, for advanced features)
- CUDA-capable GPU (optional, for accelerated simulation)

### Installation

```bash
# Clone and setup
git clone https://github.com/kryptologyst/Mobile-Robot-Navigation-System.git
cd Mobile-Robot-Navigation-System

# Install dependencies
pip install -r requirements.txt

# Run basic demo
python scripts/run_demo.py

# Launch interactive visualization
streamlit run demo/app.py
```

### Basic Usage

```python
from src.navigation import NavigationSystem
from src.environments import GridEnvironment

# Create environment
env = GridEnvironment(size=(20, 20), obstacles=obstacle_map)

# Initialize navigation system
nav = NavigationSystem(env)

# Plan and execute navigation
path = nav.plan_path(start=(0, 0), goal=(19, 19))
nav.execute_path(path)
```

## Architecture

```
src/
├── navigation/          # Core navigation algorithms
├── control/            # Control systems (PID, MPC, etc.)
├── planning/           # Path planning algorithms
├── sensors/            # Sensor simulation and fusion
├── environments/       # Simulation environments
├── evaluation/         # Metrics and benchmarking
└── utils/              # Utilities and helpers

robots/
├── urdf/              # Robot descriptions
├── meshes/            # 3D models
└── config/            # Robot configurations

config/
├── navigation.yaml    # Navigation parameters
├── control.yaml       # Control system settings
└── sensors.yaml       # Sensor configurations

demo/
├── app.py             # Streamlit visualization
├── notebooks/         # Jupyter notebooks
└── assets/            # Demo assets and videos
```

## Features

### Path Planning
- **A***: Optimal pathfinding with heuristic functions
- **RRT***: Sampling-based planning for complex environments
- **Lattice Planners**: Kinematically feasible trajectories
- **Collision Checking**: Real-time obstacle avoidance

### Control Systems
- **PID Control**: Proportional-Integral-Derivative control
- **Model Predictive Control**: Constraint-aware trajectory tracking
- **Adaptive Control**: Self-tuning parameters
- **Safety Limits**: Velocity and acceleration constraints

### Sensor Simulation
- **LiDAR**: 2D/3D laser scanning simulation
- **IMU**: Inertial measurement unit with noise models
- **Wheel Odometry**: Encoder-based position estimation
- **Sensor Fusion**: EKF/UKF for state estimation

### Evaluation Metrics
- **Path Quality**: Length, smoothness, clearance
- **Control Performance**: Tracking error, settling time
- **Success Rate**: Goal reaching and collision avoidance
- **Computational Efficiency**: Planning time and memory usage

## Configuration

All system parameters are configurable via YAML files:

```yaml
# config/navigation.yaml
planner:
  type: "astar"  # astar, rrt_star, lattice
  heuristic: "euclidean"
  safety_margin: 0.5

control:
  type: "pid"  # pid, mpc, adaptive
  gains:
    kp: [1.0, 1.0]
    ki: [0.1, 0.1]
    kd: [0.5, 0.5]
  
safety:
  max_velocity: 2.0
  max_acceleration: 1.0
  emergency_stop: true
```

## Demos and Visualization

### Interactive Demo
```bash
streamlit run demo/app.py
```

Features:
- Real-time path planning visualization
- Parameter tuning interface
- Performance metrics dashboard
- Trajectory playback controls

### ROS 2 Integration
```bash
# Launch ROS 2 nodes
ros2 launch mobile_robot_navigation navigation.launch.py

# Visualize in RViz2
ros2 run rviz2 rviz2 -d config/navigation.rviz
```

## Evaluation and Benchmarking

### Run Standard Benchmarks
```bash
python scripts/run_benchmarks.py --scenarios all
```

### Custom Evaluation
```python
from src.evaluation import BenchmarkSuite

benchmark = BenchmarkSuite()
results = benchmark.evaluate(
    planner="astar",
    control="pid", 
    scenarios=["maze", "dynamic_obstacles"]
)
```

## Safety and Limitations

⚠️ **IMPORTANT**: This is a research/educational project. See [DISCLAIMER.md](DISCLAIMER.md) for safety information.

### Known Limitations
- Simulation-only (not tested on real robots)
- Limited to 2D navigation scenarios
- No real-time performance guarantees
- Basic sensor models (not photorealistic)

### Safety Features
- Velocity and acceleration limits
- Collision detection and avoidance
- Emergency stop mechanisms
- Dry-run simulation mode

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure code passes linting (`black`, `ruff`)
5. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{mobile_robot_navigation,
  title={Mobile Robot Navigation System},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Mobile-Robot-Navigation-System}
}
```
# Mobile-Robot-Navigation-System
