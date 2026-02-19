"""Control systems for mobile robot navigation."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass
from loguru import logger

from ..utils import SafetyLimits, clamp


@dataclass
class ControlCommand:
    """Control command for robot motion."""
    linear_velocity: Tuple[float, float]  # (vx, vy) in m/s
    angular_velocity: float  # omega in rad/s
    timestamp: float


@dataclass
class RobotState:
    """Robot state information."""
    position: Tuple[float, float]  # (x, y) in meters
    orientation: float  # theta in radians
    linear_velocity: Tuple[float, float]  # (vx, vy) in m/s
    angular_velocity: float  # omega in rad/s
    timestamp: float


class Controller(ABC):
    """Abstract base class for robot controllers."""
    
    def __init__(self, safety_limits: Optional[SafetyLimits] = None):
        """Initialize controller.
        
        Args:
            safety_limits: Safety limits for motion control
        """
        self.safety_limits = safety_limits or SafetyLimits()
        
    @abstractmethod
    def compute_control(
        self,
        current_state: RobotState,
        target_state: RobotState,
        dt: float
    ) -> ControlCommand:
        """Compute control command.
        
        Args:
            current_state: Current robot state
            target_state: Target robot state
            dt: Time step
            
        Returns:
            Control command
        """
        pass
        
    def apply_safety_limits(self, command: ControlCommand) -> ControlCommand:
        """Apply safety limits to control command.
        
        Args:
            command: Input control command
            
        Returns:
            Safety-limited control command
        """
        # Limit linear velocity
        limited_linear = self.safety_limits.limit_velocity(
            np.array(command.linear_velocity)
        )
        
        # Limit angular velocity
        limited_angular = clamp(
            command.angular_velocity,
            -self.safety_limits.max_angular_velocity,
            self.safety_limits.max_angular_velocity
        )
        
        return ControlCommand(
            linear_velocity=tuple(limited_linear),
            angular_velocity=limited_angular,
            timestamp=command.timestamp
        )


class PIDController(Controller):
    """PID controller for mobile robot navigation."""
    
    def __init__(
        self,
        kp: Tuple[float, float] = (1.0, 1.0),
        ki: Tuple[float, float] = (0.1, 0.1),
        kd: Tuple[float, float] = (0.5, 0.5),
        integral_limit: float = 10.0,
        derivative_filter: float = 0.1,
        safety_limits: Optional[SafetyLimits] = None
    ):
        """Initialize PID controller.
        
        Args:
            kp: Proportional gains (x, y)
            ki: Integral gains (x, y)
            kd: Derivative gains (x, y)
            integral_limit: Integral windup limit
            derivative_filter: Derivative filter coefficient
            safety_limits: Safety limits for motion control
        """
        super().__init__(safety_limits)
        
        self.kp = np.array(kp)
        self.ki = np.array(ki)
        self.kd = np.array(kd)
        self.integral_limit = integral_limit
        self.derivative_filter = derivative_filter
        
        # Initialize PID state
        self.integral_error = np.zeros(2)
        self.previous_error = np.zeros(2)
        self.previous_derivative = np.zeros(2)
        
        logger.info(f"Initialized PID controller with gains: kp={kp}, ki={ki}, kd={kd}")
        
    def compute_control(
        self,
        current_state: RobotState,
        target_state: RobotState,
        dt: float
    ) -> ControlCommand:
        """Compute PID control command.
        
        Args:
            current_state: Current robot state
            target_state: Target robot state
            dt: Time step
            
        Returns:
            PID control command
        """
        # Calculate position error
        current_pos = np.array(current_state.position)
        target_pos = np.array(target_state.position)
        position_error = target_pos - current_pos
        
        # Calculate velocity error
        current_vel = np.array(current_state.linear_velocity)
        target_vel = np.array(target_state.linear_velocity)
        velocity_error = target_vel - current_vel
        
        # Update integral term with windup protection
        self.integral_error += position_error * dt
        self.integral_error = np.clip(
            self.integral_error,
            -self.integral_limit,
            self.integral_limit
        )
        
        # Calculate derivative term with filtering
        derivative_error = (position_error - self.previous_error) / dt
        filtered_derivative = (
            self.derivative_filter * derivative_error +
            (1 - self.derivative_filter) * self.previous_derivative
        )
        
        # PID control law
        control_output = (
            self.kp * position_error +
            self.ki * self.integral_error +
            self.kd * filtered_derivative
        )
        
        # Update previous values
        self.previous_error = position_error
        self.previous_derivative = filtered_derivative
        
        # Create control command
        command = ControlCommand(
            linear_velocity=tuple(control_output),
            angular_velocity=0.0,  # Pure position control
            timestamp=current_state.timestamp
        )
        
        # Apply safety limits
        return self.apply_safety_limits(command)
        
    def reset(self) -> None:
        """Reset PID controller state."""
        self.integral_error = np.zeros(2)
        self.previous_error = np.zeros(2)
        self.previous_derivative = np.zeros(2)
        logger.info("Reset PID controller state")


class MPCController(Controller):
    """Model Predictive Control for mobile robot navigation."""
    
    def __init__(
        self,
        horizon: int = 10,
        dt: float = 0.1,
        q_weights: Tuple[float, float, float, float] = (1.0, 1.0, 0.1, 0.1),
        r_weights: Tuple[float, float] = (0.1, 0.1),
        safety_limits: Optional[SafetyLimits] = None
    ):
        """Initialize MPC controller.
        
        Args:
            horizon: Prediction horizon
            dt: Time step
            q_weights: State weights (x, y, vx, vy)
            r_weights: Control weights (ax, ay)
            safety_limits: Safety limits for motion control
        """
        super().__init__(safety_limits)
        
        self.horizon = horizon
        self.dt = dt
        self.q_weights = np.array(q_weights)
        self.r_weights = np.array(r_weights)
        
        # Robot dynamics matrices (simple point mass model)
        self.A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        self.B = np.array([
            [0.5 * dt**2, 0],
            [0, 0.5 * dt**2],
            [dt, 0],
            [0, dt]
        ])
        
        logger.info(f"Initialized MPC controller with horizon={horizon}, dt={dt}")
        
    def compute_control(
        self,
        current_state: RobotState,
        target_state: RobotState,
        dt: float
    ) -> ControlCommand:
        """Compute MPC control command.
        
        Args:
            current_state: Current robot state
            target_state: Target robot state
            dt: Time step
            
        Returns:
            MPC control command
        """
        # Current state vector [x, y, vx, vy]
        x0 = np.array([
            current_state.position[0],
            current_state.position[1],
            current_state.linear_velocity[0],
            current_state.linear_velocity[1]
        ])
        
        # Target state vector
        x_ref = np.array([
            target_state.position[0],
            target_state.position[1],
            target_state.linear_velocity[0],
            target_state.linear_velocity[1]
        ])
        
        # Solve MPC optimization problem
        try:
            control_sequence = self._solve_mpc(x0, x_ref)
            control_input = control_sequence[0]  # Use first control input
            
            # Convert acceleration to velocity command
            current_vel = np.array(current_state.linear_velocity)
            new_velocity = current_vel + control_input * dt
            
            command = ControlCommand(
                linear_velocity=tuple(new_velocity),
                angular_velocity=0.0,
                timestamp=current_state.timestamp
            )
            
            return self.apply_safety_limits(command)
            
        except Exception as e:
            logger.warning(f"MPC optimization failed: {e}")
            # Fallback to simple proportional control
            return self._fallback_control(current_state, target_state)
            
    def _solve_mpc(
        self,
        x0: np.ndarray,
        x_ref: np.ndarray
    ) -> np.ndarray:
        """Solve MPC optimization problem.
        
        Args:
            x0: Initial state
            x_ref: Reference state
            
        Returns:
            Optimal control sequence
        """
        # Simple MPC implementation using least squares
        # This is a simplified version - in practice, you'd use a proper QP solver
        
        n_states = 4
        n_controls = 2
        
        # Build prediction matrices
        A_pred = np.zeros((self.horizon * n_states, n_states))
        B_pred = np.zeros((self.horizon * n_states, self.horizon * n_controls))
        
        for i in range(self.horizon):
            # State prediction matrix
            A_pred[i*n_states:(i+1)*n_states, :] = np.linalg.matrix_power(self.A, i+1)
            
            # Control prediction matrix
            for j in range(i+1):
                B_pred[i*n_states:(i+1)*n_states, j*n_controls:(j+1)*n_controls] = (
                    np.linalg.matrix_power(self.A, i-j) @ self.B
                )
        
        # Reference trajectory
        x_ref_traj = np.tile(x_ref, self.horizon)
        
        # Cost function: minimize ||A_pred * x0 + B_pred * U - x_ref_traj||^2_Q + ||U||^2_R
        Q_block = np.diag(np.tile(self.q_weights, self.horizon))
        R_block = np.diag(np.tile(self.r_weights, self.horizon))
        
        # Solve normal equations
        H = B_pred.T @ Q_block @ B_pred + R_block
        f = B_pred.T @ Q_block @ (x_ref_traj - A_pred @ x0)
        
        # Solve for optimal control sequence
        U_opt = np.linalg.solve(H, f)
        
        # Reshape to get control sequence
        control_sequence = U_opt.reshape(self.horizon, n_controls)
        
        return control_sequence
        
    def _fallback_control(
        self,
        current_state: RobotState,
        target_state: RobotState
    ) -> ControlCommand:
        """Fallback proportional control.
        
        Args:
            current_state: Current robot state
            target_state: Target robot state
            
        Returns:
            Fallback control command
        """
        # Simple proportional control
        kp = 1.0
        position_error = np.array(target_state.position) - np.array(current_state.position)
        control_output = kp * position_error
        
        command = ControlCommand(
            linear_velocity=tuple(control_output),
            angular_velocity=0.0,
            timestamp=current_state.timestamp
        )
        
        return self.apply_safety_limits(command)


class AdaptiveController(Controller):
    """Adaptive controller with self-tuning parameters."""
    
    def __init__(
        self,
        initial_kp: Tuple[float, float] = (1.0, 1.0),
        learning_rate: float = 0.01,
        adaptation_rate: float = 0.1,
        safety_limits: Optional[SafetyLimits] = None
    ):
        """Initialize adaptive controller.
        
        Args:
            initial_kp: Initial proportional gains
            learning_rate: Learning rate for parameter adaptation
            adaptation_rate: Rate of parameter adaptation
            safety_limits: Safety limits for motion control
        """
        super().__init__(safety_limits)
        
        self.kp = np.array(initial_kp)
        self.learning_rate = learning_rate
        self.adaptation_rate = adaptation_rate
        
        # Performance tracking
        self.error_history = []
        self.performance_window = 10
        
        logger.info(f"Initialized adaptive controller with kp={initial_kp}")
        
    def compute_control(
        self,
        current_state: RobotState,
        target_state: RobotState,
        dt: float
    ) -> ControlCommand:
        """Compute adaptive control command.
        
        Args:
            current_state: Current robot state
            target_state: Target robot state
            dt: Time step
            
        Returns:
            Adaptive control command
        """
        # Calculate error
        position_error = np.array(target_state.position) - np.array(current_state.position)
        error_magnitude = np.linalg.norm(position_error)
        
        # Track error history
        self.error_history.append(error_magnitude)
        if len(self.error_history) > self.performance_window:
            self.error_history.pop(0)
            
        # Adapt gains based on performance
        if len(self.error_history) >= self.performance_window:
            self._adapt_gains()
            
        # Compute control
        control_output = self.kp * position_error
        
        command = ControlCommand(
            linear_velocity=tuple(control_output),
            angular_velocity=0.0,
            timestamp=current_state.timestamp
        )
        
        return self.apply_safety_limits(command)
        
    def _adapt_gains(self) -> None:
        """Adapt controller gains based on performance."""
        if len(self.error_history) < 2:
            return
            
        # Calculate performance trend
        recent_errors = self.error_history[-5:]
        older_errors = self.error_history[-10:-5] if len(self.error_history) >= 10 else []
        
        if len(older_errors) > 0:
            recent_avg = np.mean(recent_errors)
            older_avg = np.mean(older_errors)
            
            # If performance is degrading, increase gains
            if recent_avg > older_avg:
                self.kp *= (1 + self.adaptation_rate)
            # If performance is improving, decrease gains slightly
            elif recent_avg < older_avg * 0.8:
                self.kp *= (1 - self.adaptation_rate * 0.5)
                
            # Ensure gains stay within reasonable bounds
            self.kp = np.clip(self.kp, 0.1, 5.0)
            
            logger.debug(f"Adapted gains to: kp={self.kp}")


def create_controller(
    controller_type: str,
    safety_limits: Optional[SafetyLimits] = None,
    **kwargs
) -> Controller:
    """Create controller instance.
    
    Args:
        controller_type: Type of controller ("pid", "mpc", "adaptive")
        safety_limits: Safety limits for motion control
        **kwargs: Additional controller parameters
        
    Returns:
        Controller instance
    """
    if controller_type == "pid":
        return PIDController(safety_limits=safety_limits, **kwargs)
    elif controller_type == "mpc":
        return MPCController(safety_limits=safety_limits, **kwargs)
    elif controller_type == "adaptive":
        return AdaptiveController(safety_limits=safety_limits, **kwargs)
    else:
        raise ValueError(f"Unknown controller type: {controller_type}")
