"""Sensors module for mobile robot navigation."""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from loguru import logger
import time


@dataclass
class LidarReading:
    """LiDAR sensor reading."""
    ranges: List[float]  # Range measurements in meters
    angles: List[float]  # Angle measurements in radians
    timestamp: float
    max_range: float
    min_range: float


@dataclass
class IMUReading:
    """IMU sensor reading."""
    linear_acceleration: Tuple[float, float, float]  # m/s²
    angular_velocity: Tuple[float, float, float]     # rad/s
    orientation: Tuple[float, float, float]          # roll, pitch, yaw in rad
    timestamp: float


@dataclass
class WheelOdometryReading:
    """Wheel odometry reading."""
    left_wheel_velocity: float   # rad/s
    right_wheel_velocity: float # rad/s
    timestamp: float


class LidarSensor:
    """2D LiDAR sensor simulation."""
    
    def __init__(
        self,
        max_range: float = 10.0,
        min_range: float = 0.1,
        angular_resolution: float = 0.1,
        noise_std: float = 0.05,
        fov: float = 2 * np.pi
    ):
        """Initialize LiDAR sensor.
        
        Args:
            max_range: Maximum detection range in meters
            min_range: Minimum detection range in meters
            angular_resolution: Angular resolution in radians
            noise_std: Standard deviation of range noise
            fov: Field of view in radians
        """
        self.max_range = max_range
        self.min_range = min_range
        self.angular_resolution = angular_resolution
        self.noise_std = noise_std
        self.fov = fov
        
        # Generate angle array
        self.angles = np.arange(0, fov, angular_resolution)
        
        logger.info(f"Initialized LiDAR sensor: range=[{min_range}, {max_range}]m, "
                   f"resolution={angular_resolution:.3f}rad")
        
    def scan(self, robot_position: Tuple[float, float], environment) -> LidarReading:
        """Perform LiDAR scan.
        
        Args:
            robot_position: Robot position (x, y)
            environment: Environment for collision detection
            
        Returns:
            LiDAR reading
        """
        ranges = []
        
        for angle in self.angles:
            # Cast ray from robot position
            range_val = self._cast_ray(robot_position, angle, environment)
            
            # Add noise
            if range_val < self.max_range:
                range_val += np.random.normal(0, self.noise_std)
                range_val = np.clip(range_val, self.min_range, self.max_range)
                
            ranges.append(range_val)
            
        return LidarReading(
            ranges=ranges,
            angles=self.angles.tolist(),
            timestamp=time.time(),
            max_range=self.max_range,
            min_range=self.min_range
        )
        
    def _cast_ray(
        self,
        start_pos: Tuple[float, float],
        angle: float,
        environment
    ) -> float:
        """Cast ray for collision detection.
        
        Args:
            start_pos: Starting position
            angle: Ray angle
            environment: Environment for collision detection
            
        Returns:
            Range to collision
        """
        x, y = start_pos
        dx = np.cos(angle)
        dy = np.sin(angle)
        
        # Step along ray
        for step in np.arange(0, self.max_range, 0.1):
            test_x = x + step * dx
            test_y = y + step * dy
            
            # Check bounds
            if not (0 <= test_x < environment.width_meters and 
                   0 <= test_y < environment.height_meters):
                return step
                
            # Check collision
            if not environment.is_position_free(test_x, test_y):
                return step
                
        return self.max_range


class IMUSensor:
    """IMU sensor simulation."""
    
    def __init__(
        self,
        noise_std: Tuple[float, float, float] = (0.01, 0.01, 0.01),
        bias_std: Tuple[float, float, float] = (0.001, 0.001, 0.001)
    ):
        """Initialize IMU sensor.
        
        Args:
            noise_std: Standard deviation of acceleration noise (x, y, z)
            bias_std: Standard deviation of bias drift (x, y, z)
        """
        self.noise_std = np.array(noise_std)
        self.bias_std = np.array(bias_std)
        
        # Initialize bias
        self.bias = np.random.normal(0, self.bias_std)
        
        logger.info("Initialized IMU sensor")
        
    def read(self, true_acceleration: Tuple[float, float, float]) -> IMUReading:
        """Read IMU sensor.
        
        Args:
            true_acceleration: True acceleration (x, y, z)
            
        Returns:
            IMU reading
        """
        # Add bias and noise
        noisy_acceleration = np.array(true_acceleration) + self.bias + np.random.normal(0, self.noise_std)
        
        # Update bias (slow drift)
        self.bias += np.random.normal(0, self.bias_std * 0.01)
        
        return IMUReading(
            linear_acceleration=tuple(noisy_acceleration),
            angular_velocity=(0.0, 0.0, 0.0),  # Simplified - no angular velocity
            orientation=(0.0, 0.0, 0.0),       # Simplified - no orientation
            timestamp=time.time()
        )


class WheelOdometrySensor:
    """Wheel odometry sensor simulation."""
    
    def __init__(
        self,
        wheel_radius: float = 0.1,
        wheel_base: float = 0.3,
        encoder_resolution: int = 1000,
        noise_std: float = 0.01
    ):
        """Initialize wheel odometry sensor.
        
        Args:
            wheel_radius: Wheel radius in meters
            wheel_base: Distance between wheels in meters
            encoder_resolution: Encoder ticks per revolution
            noise_std: Standard deviation of velocity noise
        """
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self.encoder_resolution = encoder_resolution
        self.noise_std = noise_std
        
        logger.info(f"Initialized wheel odometry: radius={wheel_radius}m, base={wheel_base}m")
        
    def read(self, true_velocities: Tuple[float, float]) -> WheelOdometryReading:
        """Read wheel odometry.
        
        Args:
            true_velocities: True wheel velocities (left, right) in rad/s
            
        Returns:
            Wheel odometry reading
        """
        # Add noise
        noisy_left = true_velocities[0] + np.random.normal(0, self.noise_std)
        noisy_right = true_velocities[1] + np.random.normal(0, self.noise_std)
        
        return WheelOdometryReading(
            left_wheel_velocity=noisy_left,
            right_wheel_velocity=noisy_right,
            timestamp=time.time()
        )


class SensorFusion:
    """Sensor fusion for state estimation."""
    
    def __init__(self):
        """Initialize sensor fusion."""
        self.state = np.zeros(4)  # [x, y, vx, vy]
        self.covariance = np.eye(4) * 0.1
        
        logger.info("Initialized sensor fusion")
        
    def update(
        self,
        lidar_reading: Optional[LidarReading] = None,
        imu_reading: Optional[IMUReading] = None,
        odometry_reading: Optional[WheelOdometryReading] = None,
        dt: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Update state estimate using sensor readings.
        
        Args:
            lidar_reading: LiDAR reading
            imu_reading: IMU reading
            odometry_reading: Wheel odometry reading
            dt: Time step
            
        Returns:
            Updated state and covariance
        """
        # Simple sensor fusion - in practice, you'd use EKF/UKF
        if odometry_reading:
            # Use wheel odometry for velocity estimation
            left_vel = odometry_reading.left_wheel_velocity
            right_vel = odometry_reading.right_wheel_velocity
            
            # Convert to linear and angular velocities
            linear_vel = (left_vel + right_vel) * 0.1 / 2  # Simplified
            angular_vel = (right_vel - left_vel) * 0.1 / 0.3  # Simplified
            
            # Update velocity estimate
            self.state[2] = linear_vel * np.cos(self.state[3])  # vx
            self.state[3] = linear_vel * np.sin(self.state[3])  # vy
            
        # Predict state
        self.state[0] += self.state[2] * dt  # x
        self.state[1] += self.state[3] * dt  # y
        
        # Update covariance (simplified)
        self.covariance += np.eye(4) * 0.01
        
        return self.state.copy(), self.covariance.copy()
        
    def get_position(self) -> Tuple[float, float]:
        """Get estimated position.
        
        Returns:
            Estimated position (x, y)
        """
        return (self.state[0], self.state[1])
        
    def get_velocity(self) -> Tuple[float, float]:
        """Get estimated velocity.
        
        Returns:
            Estimated velocity (vx, vy)
        """
        return (self.state[2], self.state[3])
