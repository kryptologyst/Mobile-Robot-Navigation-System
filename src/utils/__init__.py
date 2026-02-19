"""Utility functions and classes for the mobile robot navigation system."""

import random
import numpy as np
import torch
from typing import Any, Dict, List, Optional, Tuple, Union
from loguru import logger
import yaml
from pathlib import Path


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic seeds for all random number generators.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Set PyTorch to deterministic mode
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Set deterministic seed to {seed}")


def get_device() -> str:
    """Get the best available device for computation.
    
    Returns:
        Device string: 'cuda', 'mps', or 'cpu'
    """
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    
    logger.info(f"Saved configuration to {config_path}")


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-π, π].
    
    Args:
        angle: Input angle in radians
        
    Returns:
        Normalized angle in radians
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two points.
    
    Args:
        p1: First point (x, y)
        p2: Second point (x, y)
        
    Returns:
        Euclidean distance
    """
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def manhattan_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate Manhattan distance between two points.
    
    Args:
        p1: First point (x, y)
        p2: Second point (x, y)
        
    Returns:
        Manhattan distance
    """
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


def diagonal_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate diagonal distance between two points.
    
    Args:
        p1: First point (x, y)
        p2: Second point (x, y)
        
    Returns:
        Diagonal distance
    """
    dx = abs(p1[0] - p2[0])
    dy = abs(p1[1] - p2[1])
    return dx + dy + (np.sqrt(2) - 2) * min(dx, dy)


def wrap_to_pi(angle: float) -> float:
    """Wrap angle to [-π, π] range.
    
    Args:
        angle: Input angle in radians
        
    Returns:
        Wrapped angle in radians
    """
    return ((angle + np.pi) % (2 * np.pi)) - np.pi


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value between min and max.
    
    Args:
        value: Input value
        min_val: Minimum value
        max_val: Maximum value
        
    Returns:
        Clamped value
    """
    return max(min_val, min(value, max_val))


class Timer:
    """Simple timer context manager."""
    
    def __init__(self, name: str = "Timer"):
        """Initialize timer.
        
        Args:
            name: Timer name for logging
        """
        self.name = name
        self.start_time = None
        
    def __enter__(self):
        """Start timing."""
        import time
        self.start_time = time.time()
        return self
        
    def __exit__(self, *args):
        """End timing and log duration."""
        import time
        duration = time.time() - self.start_time
        logger.info(f"{self.name}: {duration:.4f}s")


class RateLimiter:
    """Rate limiter for controlling execution frequency."""
    
    def __init__(self, frequency: float):
        """Initialize rate limiter.
        
        Args:
            frequency: Target frequency in Hz
        """
        self.period = 1.0 / frequency
        self.last_time = 0.0
        
    def wait(self) -> None:
        """Wait to maintain target frequency."""
        import time
        current_time = time.time()
        elapsed = current_time - self.last_time
        
        if elapsed < self.period:
            time.sleep(self.period - elapsed)
            
        self.last_time = time.time()


class SafetyLimits:
    """Safety limits for robot motion."""
    
    def __init__(
        self,
        max_velocity: float = 2.0,
        max_acceleration: float = 1.0,
        max_angular_velocity: float = 1.0,
        collision_margin: float = 0.3
    ):
        """Initialize safety limits.
        
        Args:
            max_velocity: Maximum linear velocity (m/s)
            max_acceleration: Maximum linear acceleration (m/s²)
            max_angular_velocity: Maximum angular velocity (rad/s)
            collision_margin: Safety margin for collision avoidance (m)
        """
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.max_angular_velocity = max_angular_velocity
        self.collision_margin = collision_margin
        
    def limit_velocity(self, velocity: np.ndarray) -> np.ndarray:
        """Apply velocity limits.
        
        Args:
            velocity: Input velocity vector [vx, vy]
            
        Returns:
            Limited velocity vector
        """
        speed = np.linalg.norm(velocity)
        if speed > self.max_velocity:
            velocity = velocity * (self.max_velocity / speed)
        return velocity
        
    def limit_acceleration(self, acceleration: np.ndarray) -> np.ndarray:
        """Apply acceleration limits.
        
        Args:
            acceleration: Input acceleration vector [ax, ay]
            
        Returns:
            Limited acceleration vector
        """
        magnitude = np.linalg.norm(acceleration)
        if magnitude > self.max_acceleration:
            acceleration = acceleration * (self.max_acceleration / magnitude)
        return acceleration
