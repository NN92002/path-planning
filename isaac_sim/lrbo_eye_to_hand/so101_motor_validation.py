"""Opt-in deterministic position-command validation of simulated motor telemetry."""
import json
import math

import numpy as np

from so101_trace import JOINTS, MOUNT, TracePlanner


def run_experiments(scene, world, stage, servo, monitor, saved_route):
    """Exercise statics, free motion, payload changes, and a bounded table probe."""
    park = servo.target.copy()
    physics_dt = world.get_physics_dt()
    steps_per_frame = round(world.get_rendering_dt() / physics_dt)

    def move(goal, seconds):
        origin = servo.target.copy()
        count = max(1, math.ceil(seconds / (physics_dt * steps_per_frame)))
        for f in np.linspace(0., 1., count + 1)[1:]:
            blend = f * f * (3 - 2 * f)
            servo.set_joint_position_targets(origin + blend * (goal - origin))
            for _ in range(steps_per_frame):
                world.step(render=False)

    def posture(arm):
        goal = park.copy()
        goal[0, servo.order[:5]] = arm
        return goal

    q = park[0, servo.order[:5]]
    alt = posture(q + [.16, .12, -.16, -.13, 0.])
    monitor.phase = 'static_park'
    move(park, 1.5)
    monitor.phase = 'static_second_pose'
    move(alt, 1.)
    move(alt, 1.5)
    monitor.phase = 'free_motion_slow'
    move(park, 2.)
    monitor.phase = 'free_motion_fast'
    move(alt, .6)
    move(alt, .5)

    robot = servo.robot
    masses = robot.get_body_masses().copy()
    link = robot.get_link_index('gripper_link')
    try:
        for extra in (.03, .06):
            monitor.phase = f'payload_{extra * 1000:.0f}g'
            loaded = masses.copy()
            loaded[0, link] += extra
            robot.set_body_masses(loaded)
            move(park, 1.)
            move(alt, 1.)
            move(alt, 1.)
    finally:
        robot.set_body_masses(masses)
    move(park, 1.)

    # Use the last known tabletop posture solely as the IK seed for a separate
    # low-speed probe. Command limit and duration are fixed, independent of Fz.
    if saved_route.is_file():
        route = json.loads(saved_route.read_text())
        planner = TracePlanner(scene.fabric_surface, scene.get_prim_world_matrix(stage, MOUNT))
        if route['surface_seed'] == scene.fabric_surface.source.seed and np.allclose(route['mount'], planner.base):
            final = np.asarray(route['joints'][-1], dtype=float)
            tip = planner.point(final)
            above = planner.solve(tip + [0, 0, .015], final, 0.)
            transfer = planner.transfer(q, above, 0.)
            monitor.phase = 'probe_approach'
            for waypoint in transfer:
                move(posture(waypoint), .025)
            p = servo.model.p
            saved_effort, saved_current = p['effort_limit_nm'], p['current_limit_a']
            try:
                p['effort_limit_nm'], p['current_limit_a'] = .65, .65
                move(posture(final), 1.)
                monitor.phase = 'table_contact_probe'
                from scipy.optimize import least_squares
                contact_target = tip - [0, 0, .002]
                probe = least_squares(lambda angles: np.r_[1000 * (planner.point(angles) - contact_target),
                                                           .2 * (angles - final)],
                                      final, bounds=planner.bounds).x
                if np.linalg.norm(planner.point(probe) - contact_target) < .00015:
                    move(posture(probe), .55)
                    move(posture(probe), .25)
                    move(posture(above), .6)
            finally:
                p['effort_limit_nm'], p['current_limit_a'] = saved_effort, saved_current
            monitor.phase = 'probe_return'
            for waypoint in reversed(transfer[:-1]):
                move(posture(waypoint), .025)
            move(park, 1.)
    monitor.phase = 'fabric_trace'
