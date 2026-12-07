"""Explicit voltage-driven SO-101 actuator and replaceable telemetry interface."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from so101_trace import JOINTS, URDF


MOTORS = (*JOINTS, 'gripper')
CONFIG = URDF.parent / 'sts3215_telemetry.json'


def load_config():
    return json.loads(Path(CONFIG).read_text())


def friction(p, velocity):
    s = abs(velocity) / p['stribeck_speed_rad_s']
    dry = p['coulomb_nm'] + p['stribeck_nm'] * np.exp(-s**2)
    return dry * np.tanh(velocity / p['friction_smoothing_rad_s']) + p['viscous_nm_per_rad_s'] * velocity


@dataclass(frozen=True)
class MotorObservation:
    """Public bus-like input to the estimator. Units are SI, ordered by MOTORS."""

    time: float
    target: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reported_current: np.ndarray
    estimated_load_raw: np.ndarray


class VirtualServo:
    def __init__(self, config):
        self.p = config
        self.integral = np.zeros(len(MOTORS))
        self.gain_scale = np.ones(len(MOTORS))
        self.gain_scale[-1] = config['jaw_gain_scale']
        self.arm_position_scale = 1.

    def reset(self):
        self.integral.fill(0.)
        self.arm_position_scale = 1.

    def step(self, target, position, velocity, dt):
        p = self.p
        error = target - position
        emf = p['ke_effective_v_per_rad_s'] * velocity
        proportional = self.gain_scale * (p['kp_v_per_rad'] * error - p['kd_v_per_rad_s'] * velocity)
        proposed = np.clip(self.integral + self.gain_scale * p['ki_v_per_rad_s_integral'] * error * dt,
                           -p['integral_limit_v'], p['integral_limit_v'])
        drag = friction(p, velocity)
        kt, resistance = p['kt_output_nm_per_a'], p['resistance_ohm']
        low = np.maximum(-p['current_limit_a'], (drag - p['effort_limit_nm']) / kt)
        high = np.minimum(p['current_limit_a'], (drag + p['effort_limit_nm']) / kt)
        command = proportional + proposed
        voltage = np.clip(command, -p['supply_v'], p['supply_v'])
        unconstrained = (voltage - emf) / resistance
        saturated = np.where(error > 0, (command > voltage) | (unconstrained > high),
                             (command < voltage) | (unconstrained < low))
        self.integral = np.where(saturated, self.integral, proposed)
        voltage = np.clip(proportional + self.integral, -p['supply_v'], p['supply_v'])
        current = np.clip((voltage - emf) / resistance, -p['current_limit_a'], p['current_limit_a'])
        # Firmware torque cap is a current cap in the driving quadrant.
        current = np.where(low <= high, np.clip(current, low, high), current)
        applied_voltage = np.clip(emf + resistance * current, -p['supply_v'], p['supply_v'])
        current = np.clip((applied_voltage - emf) / resistance, -p['current_limit_a'], p['current_limit_a'])
        effort = np.clip(kt * current - drag, -p['effort_limit_nm'], p['effort_limit_nm'])
        resolution = p['current_resolution_a']
        reported = np.rint(abs(current) / resolution) * resolution
        load = np.rint(applied_voltage / p['supply_v'] * p['load_full_scale_raw']).astype(int)
        return current, reported, applied_voltage, load, effort


class IsaacServoAdapter:
    """Keep the planner's position-target API while replacing the PhysX drive."""

    def __init__(self, robot, config):
        self.robot = robot
        self.model = VirtualServo(config)
        self.order = [list(robot.dof_names).index(name) for name in MOTORS]
        self.target = robot.get_joint_positions().copy()
        self.command_position = self.target.copy()
        self.disable_drives()
        self.observation = None
        self.telemetry = None

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def set_joint_position_targets(self, values):
        self.target = np.asarray(values).copy()

    def hold_position(self):
        self.target = self.robot.get_joint_positions().copy()
        self.command_position = self.target.copy()
        self.model.reset()

    def disable_drives(self):
        zeros = np.zeros_like(self.target)
        self.robot.set_gains(kps=zeros, kds=zeros, save_to_usd=True)
        self.robot.set_armatures(np.full_like(self.target, self.model.p['armature_output_kg_m2']))

    def reset(self):
        self.model.reset()
        self.target = self.robot.get_joint_positions().copy()
        self.command_position = self.target.copy()
        self.disable_drives()
        self.observation = self.telemetry = None

    def step(self, now, dt):
        target = self.target[0, self.order]
        limit = self.model.p['setpoint_slew_rad_s'] * dt
        self.command_position += np.clip(self.target - self.command_position, -limit, limit)
        slewed = self.command_position[0, self.order]
        q = self.robot.get_joint_positions()[0, self.order]
        dq = self.robot.get_joint_velocities()[0, self.order]
        internal, reported, volts, load, output = self.model.step(slewed, q, dq, dt)
        efforts = np.zeros_like(self.target)
        efforts[0, self.order] = output
        self.robot.set_joint_efforts(efforts)
        self.observation = MotorObservation(now, target, q, dq, reported, load)
        self.telemetry = dict(internal_current_a=internal, motor_voltage_v=volts, output_torque_nm=output,
                              servo_target_rad=slewed,
                              position_error_rad=target - q,
                              reported_current_raw=np.rint(reported / self.model.p['current_resolution_a']).astype(int),
                              present_load_register=np.abs(load) | np.where(load < 0, 1 << 10, 0))
