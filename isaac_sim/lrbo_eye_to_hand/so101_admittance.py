"""Motor-estimated normal force control and along-line UR5e yielding."""
import numpy as np

from so101_trace import HEIGHT, UR5E_MARGIN, SO101Trace


class SO101AdmittanceTrace(SO101Trace):
    force_target = 1.0
    force_band = .40
    mass = 1.2
    upward_damping = 400.
    downward_damping = 1000.
    max_upward_speed = .003
    max_downward_speed = .00040
    contact_force_limit = 3.
    tool_test_guard_m = .010
    unload_start_n = 1.45
    unload_release_n = 1.20
    contact_resume_n = .76
    min_command_clearance = .00012
    contact_allowance_m = .00130
    waypoint_transition_s = .45
    rising_force_lead_s = .04

    def __init__(self, *args, monitor, yield_to_ur5e=True, allow_both_jaws=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.monitor = monitor
        self.yield_to_ur5e = yield_to_ur5e
        self.feedback_cutoff_hz = float(monitor.p['admittance_feedback_cutoff_hz'])
        if not 0. < self.feedback_cutoff_hz < monitor.p['estimation_hz'] / 2.:
            raise ValueError('SO-101 admittance cutoff must be positive and below half the estimation rate')
        jaw_links = ('gripper_link', 'moving_jaw_so101_v1_link')
        self.table_contact_links = jaw_links if allow_both_jaws else (monitor.model.contact_link,)

    @staticmethod
    def surface_start(surface, points, descent_start):
        approach = points[descent_start:]
        height = surface.height_xy(approach[:, :2], bridge_gap=True)
        near_surface = np.flatnonzero(approach[:, 2] - height <= HEIGHT + .0002)
        if not len(near_surface):
            raise ValueError('SO-101 path has no surface approach')
        return descent_start + int(near_surface[0])

    def begin(self, current, message):
        self.force_start = self.surface_start(self.planner.surface, self.points, self.descent_start)
        self.xy_yield = None
        if self.planner.obstacle is not None and self.yield_to_ur5e:
            self.xy_yield = AlongLineYield(self.points[self.force_start, :2], self.points[-1, :2],
                                           self.feedback_cutoff_hz, physical=self.planner.obstacle.tool_contact)
        self.monitor.force_control.clear()
        self.offset = self.velocity = 0.
        self.force_time = None
        self.feedback = None
        self.tare_samples = []
        self.tare = None
        self.ready_since = None
        self.last_contact = -np.inf
        self.overload_since = None
        self.unloading = False
        self.recovering_contact = True
        self.force_index = None
        super().begin(current, message)

    def stop(self, message):
        self.monitor.force_control.clear()
        self.robot.model.arm_position_scale = 1.
        super().stop(message)

    def tick(self):
        if not self.yield_to_ur5e and self.monitor.truth_rows:
            peak = self.monitor.truth_rows[-1]['ur5e_truth_peak_n']
            if not np.isfinite(peak) or peak >= .12:
                self.stop('SO-101 resumed trace stopped: UR5e contact')
                return
        if self.index < self.force_start:
            super().tick()
            return
        if not self.monitor.rows:
            return
        row = self.monitor.rows[-1]
        now = float(self.world.current_time)
        stamp, force = row['simulation_s'], row['fz_n']
        if not np.isfinite(force) or now - stamp > .1 or abs(force) > 6.:
            self.stop('SO-101 admittance stopped: invalid or excessive estimated Fz')
            return
        if stamp == self.force_time:
            return
        dt = stamp - self.force_time if self.force_time is not None else 0.
        self.force_time = stamp
        obstacle = self.planner.obstacle
        physical = self.xy_yield is not None and self.xy_yield.physical
        if obstacle is not None:
            try:
                obstacle.update()
            except ValueError as error:
                self.stop(f'SO-101 stopped: {error}')
                return
        current = self.robot.get_joint_positions()[0]
        arm = current[self.arm_indices]
        table, other_arm = self.planner.clearance(arm, current[self.jaw_index],
                                                  contact_links=self.table_contact_links, contact_allowance=self.contact_allowance_m,
                                                  allow_tool_contact=physical)
        if table < 0 or other_arm < (self.tool_test_guard_m if physical else UR5E_MARGIN):
            self.stop(f'SO-101 admittance stopped at waypoint {self.index}: '
                      f'clearance {table * 1000:.3f} mm, arm margin {other_arm * 1000:.1f} mm')
            return

        if self.force_index != self.index:
            self.force_index = self.index
            self.ready_since = None
            self.path_fraction = 1. if self.index == self.force_start else 0.
            nominal = self.joints[self.index]
            delta = 1e-5
            tip = self.planner.point(nominal)
            jac = np.column_stack([(self.planner.point(nominal + change) - tip) / delta
                                   for change in np.eye(len(nominal)) * delta])
            inverse = np.linalg.pinv(jac, rcond=1e-4)
            self.z_direction = inverse[:, 2]
            if self.xy_yield is not None:
                tangent = np.r_[self.xy_yield.tangent, 0.]
                self.xy_direction = inverse @ tangent
                if np.linalg.norm(jac @ self.xy_direction - tangent) > .05:
                    self.stop('SO-101 stopped: insufficient along-line authority')
                    return
            if abs((jac @ self.z_direction)[2] - 1.) > .05:
                self.stop('SO-101 admittance stopped: insufficient vertical motion')
                return

        truth = self.monitor.truth_rows[-1]
        normal = truth['truth_normal_fz_n']
        peak = truth['truth_substep_peak_fz_n']
        if physical:
            ur5e_force = np.array([truth[f'ur5e_truth_f{axis}_n'] for axis in 'xyz'])
            ur5e_peak = truth['ur5e_truth_peak_n']
            if not np.all(np.isfinite(ur5e_force)) or not np.isfinite(ur5e_peak) or ur5e_peak > 5.:
                self.stop('SO-101 stopped: invalid or excessive UR5e contact')
                return
            force -= ur5e_force[2]
        if not np.isfinite(normal) or not np.isfinite(peak):
            self.stop('SO-101 admittance stopped: simulator contact feedback unavailable')
            return
        if normal > self.contact_force_limit:
            if self.overload_since is None:
                self.overload_since = stamp
        else:
            self.overload_since = None
        sustained_overload = self.overload_since is not None and stamp - self.overload_since >= .10
        if sustained_overload or peak > 2 * self.contact_force_limit:
            self.stop(f'SO-101 admittance stopped: PhysX contact overload '
                      f'({normal:.2f} N mean, {peak:.2f} N substep peak)')
            # Release pressure toward the prechecked above-table posture.
            self.target[self.arm_indices] = self.joints[self.index]
            self.robot.set_joint_position_targets(self.target[None, :])
            return
        if normal > .50:
            self.last_contact = stamp
        self.unloading = normal > (self.unload_release_n if self.unloading else self.unload_start_n)
        self.recovering_contact = (normal < self.contact_resume_n if self.recovering_contact
                                   else stamp - self.last_contact >= .10)
        if self.tare is None:
            elapsed = now - self.command_time
            self.robot.model.arm_position_scale = .60
            if elapsed >= .65 and normal <= .05:
                self.tare_samples.append(force)
            if elapsed >= 1.35 and len(self.tare_samples) >= 24:
                self.tare = float(np.median(self.tare_samples))
                self.status(f'SO-101 motor Fz tare {self.tare:.2f} N')
            elif elapsed > 2.:
                self.stop('SO-101 admittance stopped: could not collect an unloaded tare')
            return
        # Tare and filter the motor estimate before forming the admittance error.
        position = self.planner.point(arm)
        # The unloaded bias was identified at the starting posture only.
        traveled = np.linalg.norm(position[:2] - self.points[self.force_start, :2])
        local_tare = self.tare * max(0., 1. - traveled / .020)
        previous_feedback = self.feedback
        feedback = self.filter_feedback(force - local_tare, dt)
        error = feedback - self.force_target
        lead = 0.
        if previous_feedback is not None and dt > 0. and normal > 1.:
            lead = float(np.clip(self.rising_force_lead_s * (feedback - previous_feedback) / dt, 0., .55))
        guarded_error = error + lead
        damping = self.upward_damping if guarded_error > 0. else self.downward_damping
        self.velocity += -np.expm1(-damping * dt / self.mass) * (guarded_error / damping - self.velocity)
        in_contact = not self.recovering_contact
        clearance_low = table < self.min_command_clearance
        if self.unloading or clearance_low:
            # Simulator-only protection. Brake XY and unload before the hard trip.
            force_relief = np.clip((normal - self.unload_release_n) * .002, 0., .002)
            clearance_relief = max(0., (self.min_command_clearance - table) * 12.)
            self.velocity = max(self.velocity, force_relief, clearance_relief)
        elif not in_contact:
            self.velocity = min(self.velocity, -.00020)
        elif normal > 1.16:
            self.velocity = float(np.clip(self.velocity, 0., .0006))
        elif normal < .66:
            self.velocity = min(self.velocity, -.00010)
        else:
            self.velocity = min(self.velocity, .00025)
        self.velocity = float(np.clip(self.velocity, -self.max_downward_speed, self.max_upward_speed))
        self.offset = float(np.clip(self.offset + self.velocity * dt, -.0025, .003))
        nominal = self.joints[self.index]
        blocked = False
        approach_scale = 1.
        if self.xy_yield is not None:
            _, ahead = self.planner.clearance(nominal + self.z_direction * self.offset, self.jaw)
            horizontal = np.array([row['fx_n'], row['fy_n']])
            if not np.all(np.isfinite(horizontal)):
                self.stop('SO-101 stopped: invalid XY force estimate')
                return
            was_blocked = self.xy_yield.started is not None
            if physical:
                approach_scale = .23 if ahead < .025 else 1.
                blocked = self.xy_yield.step_contact(horizontal, ur5e_force[:2], ur5e_peak, dt, stamp)
                if blocked and not was_blocked:
                    self.contact_nominal = arm - self.z_direction * self.offset
                    self.status(f'Physical UR5e contact: retreating along the reference line ({ur5e_peak:.2f} N peak)')
            else:
                blocked = self.xy_yield.step(horizontal, other_arm, ahead, dt, stamp)
                if blocked and not was_blocked:
                    self.status(f'UR5e proximity: retreating along the reference line (gap {other_arm * 1000:.1f} mm)')
            self.monitor.force_control.update(ur5e_margin=other_arm,
                                              parallel_force=self.xy_yield.measured,
                                              proximity_force=self.xy_yield.virtual,
                                              ur5e_parallel_force=self.xy_yield.contact,
                                              xy_offset=self.xy_yield.offset)
        if self.index > self.force_start:
            # Freeze horizontal progress on rising force while Z unloads.
            speed_scale = float(np.clip((.55 - guarded_error) / .35, 0., 1.))
            if blocked or not in_contact or self.unloading or clearance_low:
                speed_scale = 0.
            self.path_fraction = min(1., self.path_fraction + speed_scale * approach_scale * dt / self.waypoint_transition_s)
            blend = self.path_fraction**2 * (3. - 2. * self.path_fraction)
            previous = self.joints[self.index - 1]
            nominal = previous + blend * (nominal - previous)
        if self.xy_yield is not None and blocked:
            if physical:
                nominal = self.contact_nominal
            along = float((self.planner.point(nominal)[:2] - self.xy_yield.origin) @ self.xy_yield.tangent)
            self.xy_yield.limit_retreat(along)
            self.monitor.force_control['xy_offset'] = self.xy_yield.offset
            nominal = nominal + self.xy_direction * self.xy_yield.offset
        command = self.safe_command(nominal)
        if command is None:
            self.stop('SO-101 admittance stopped: commanded clearance limit reached')
            return
        self.monitor.force_control.update(target=self.force_target, offset=self.offset, feedback=self.feedback)
        self.target[self.arm_indices] = command
        self.robot.set_joint_position_targets(self.target[None, :])

        if blocked:
            self.ready_since = None
            if stamp - self.xy_yield.started >= self.xy_yield.hold_s:
                if physical:
                    if stamp - self.xy_yield.last_hit >= .15:
                        self.stop('SO-101 released physical UR5e contact and stopped')
                    elif stamp - self.xy_yield.started >= 2.:
                        self.stop('SO-101 stopped: UR5e contact did not release')
                else:
                    self.stop('SO-101 yielded to UR5e and stopped')
            return

        xy_error = np.linalg.norm(position[:2] - self.points[self.index, :2])
        # Force tracking uses the motor estimate. PhysX guards the contact envelope.
        if self.path_fraction == 1. and abs(error) <= self.force_band and xy_error <= .0005 and in_contact and not self.unloading and not clearance_low:
            if self.ready_since is None:
                self.ready_since = stamp
            if stamp - self.ready_since >= .05:
                self.index += 1
                self.command_time = now
                if self.index == len(self.joints):
                    self.active = False
                    self.robot.model.arm_position_scale = 1.
                    self.result = 'SO-101 inset trace complete'
                    self.status(self.result)
                return
        else:
            self.ready_since = None
        if now - self.command_time > 12.:
            self.stop(f'SO-101 admittance stopped at waypoint {self.index}: '
                      f'Fz={self.feedback:.2f} N, Z offset={self.offset * 1000:.2f} mm, XY error={xy_error * 1000:.2f} mm')

    def filter_feedback(self, force, dt):
        if self.feedback is None:
            self.feedback = force
        else:
            alpha = -np.expm1(-2 * np.pi * self.feedback_cutoff_hz * dt)
            self.feedback += alpha * (force - self.feedback)
        return self.feedback

    def safe_command(self, nominal):
        physical = self.xy_yield is not None and self.xy_yield.physical
        margin = self.tool_test_guard_m if physical else UR5E_MARGIN

        def checked(offset):
            angles = np.clip(nominal + self.z_direction * offset, *self.planner.bounds)
            table, other = self.planner.clearance(angles, self.jaw, contact_links=self.table_contact_links,
                                                      contact_allowance=self.contact_allowance_m,
                                                      allow_tool_contact=physical)
            return angles if table >= self.min_command_clearance and other >= margin else None

        command = checked(self.offset)
        if command is not None:
            return command
        command = checked(0.)
        if command is None:
            return None
        safe, unsafe = 0., self.offset
        for _ in range(8):
            middle = (safe + unsafe) / 2.
            trial = checked(middle)
            if trial is None:
                unsafe = middle
            else:
                safe, command = middle, trial
        self.offset, self.velocity = safe, 0.
        return command


class AlongLineYield:
    """Bounded feed retreat from motor load and a virtual clearance buffer."""

    guard_m = .028
    verify_m = .036
    hold_s = 1.1

    def __init__(self, origin, end, cutoff_hz, *, physical=False):
        self.origin = np.asarray(origin)
        direction = np.asarray(end) - self.origin
        length = np.linalg.norm(direction)
        if length < .001:
            raise ValueError('SO-101 XY admittance needs a nonzero reference line')
        self.tangent = direction / length
        self.cutoff_hz = cutoff_hz
        self.physical = physical
        self.contact = 0.
        self.last_hit = -np.inf
        self.offset = self.speed = self.measured = self.virtual = 0.
        self.started = None

    def step(self, force_xy, clearance, ahead_clearance, dt, stamp):
        raw = float(force_xy @ self.tangent)
        self.measured += -np.expm1(-2 * np.pi * self.cutoff_hz * dt) * (raw - self.measured)
        approaching = ahead_clearance < clearance + .0005
        in_buffer = approaching and min(clearance, ahead_clearance) <= self.guard_m
        opposing_load = approaching and clearance < self.verify_m and self.measured < -.45
        if self.started is None and (in_buffer or opposing_load):
            self.started = stamp
        if self.started is None:
            return False
        self.virtual = -min(2., 200. * max(0., self.verify_m - min(clearance, ahead_clearance)))
        projected = min(0., self.measured) if clearance < self.verify_m else 0.
        self.speed += -np.expm1(-600. * dt / 1.2) * ((self.virtual + projected) / 600. - self.speed)
        self.offset = max(-.004, self.offset + max(self.speed, -.004) * dt)
        return True

    def step_contact(self, motor_xy, contact_xy, peak, dt, stamp):
        alpha = -np.expm1(-2 * np.pi * self.cutoff_hz * dt)
        self.measured += alpha * (float(motor_xy @ self.tangent) - self.measured)
        self.contact += alpha * (float(contact_xy @ self.tangent) - self.contact)
        if peak >= .12:
            self.last_hit = stamp
            if self.started is None:
                self.started = stamp
        if self.started is None:
            return False
        drive = min(0., .8 * self.contact + .2 * self.measured)
        retreat_speed = min(-.0007, drive / 600.)
        self.speed += -np.expm1(-600. * dt / 1.2) * (retreat_speed - self.speed)
        self.offset = max(-.004, self.offset + max(self.speed, -.003) * dt)
        return True

    def limit_retreat(self, distance_from_start):
        self.offset = max(self.offset, -max(0., distance_from_start))


APPROACH_CONTACT_COMPLETE = 'SO-101 released UR5e approach contact and backed clear'


class SO101ApproachContact(SO101Trace):
    """Approach the held UR5e, unload the contact, and return to a clear waypoint."""

    backout_margin = .030

    def __init__(self, *args, monitor, **kwargs):
        super().__init__(*args, **kwargs)
        self.monitor = monitor
        self.contact_link = monitor.model.contact_link

    def begin_contact_test(self, current, conflict):
        if conflict['phase'] != 'transfer':
            raise ValueError('The chosen UR5e pose does not obstruct the transfer before descent')
        last = min(self.descent_start, conflict['waypoint'] + 5)
        self.begin_transfer(current, current[self.arm_indices], last)
        self.slow_at = max(0., self.arc[conflict['waypoint']] - .009)
        self.status('SO-101 executing the transfer toward held UR5e before descent')

    def begin_transfer(self, current, initial_arm, last, index=0):
        self.commands = np.vstack((initial_arm, self.joints[:last + 1]))
        self.command_points = np.array([self.planner.point(arm) for arm in self.commands])
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.command_points, axis=0), axis=1))]
        self.progress = self.arc[index]
        self.slow_at = self.progress
        self.last_stamp = None
        self.yield_controller = None
        self.contact_anchor = None
        self.backout_end = None
        self.result = None
        self.target = current.copy()
        self.started = float(self.world.current_time)
        self.robot.model.arm_position_scale = .60
        self.monitor.phase = 'approach_contact_test'
        self.monitor.force_control.clear()
        self.active = True

    def stop(self, message):
        self.monitor.force_control.clear()
        self.robot.model.arm_position_scale = 1.
        super().stop(message)

    def tick(self):
        if not self.monitor.rows:
            return
        row = self.monitor.rows[-1]
        stamp = row['simulation_s']
        if float(self.world.current_time) - stamp > .1:
            self.stop('SO-101 approach stopped: stale contact feedback')
            return
        if self.last_stamp == stamp:
            return
        dt = 0. if self.last_stamp is None else stamp - self.last_stamp
        self.last_stamp = stamp
        try:
            self.planner.obstacle.update()
        except ValueError as error:
            self.stop(f'SO-101 stopped: {error}')
            return

        current = self.robot.get_joint_positions()[0]
        arm, jaw = current[self.arm_indices], float(current[self.jaw_index])
        clearance, margin = self.planner.clearance(arm, jaw, allow_tool_contact=True, refine_margin=.015)
        if clearance < 0 or margin < .015:
            self.stop(f'SO-101 approach stopped: clearance {1000 * clearance:.1f} mm, arm margin {1000 * margin:.1f} mm')
            return
        truth = self.monitor.truth_rows[-1]
        peak = truth['ur5e_truth_peak_n']
        contact_xy = np.array([truth['ur5e_truth_fx_n'], truth['ur5e_truth_fy_n']])
        motor_xy = np.array([row['fx_n'], row['fy_n']])
        if not np.isfinite(np.r_[peak, contact_xy, motor_xy]).all() or peak > 5.:
            self.stop('SO-101 approach stopped: invalid or excessive UR5e contact')
            return

        command = self.target[self.arm_indices]
        if self.backout_end is not None and peak >= .12:
            self.stop('SO-101 backout stopped: repeated UR5e contact')
            return
        if peak >= .12 and self.yield_controller is None:
            self.contact_anchor = arm.copy()
            segment = int(np.clip(np.searchsorted(self.arc, self.progress, side='right'), 1, len(self.arc) - 1))
            lo, hi = max(0, segment - 2), min(len(self.arc) - 1, segment + 2)
            tangent_start, tangent_end = self.command_points[[lo, hi], :2]
            self.yield_controller = AlongLineYield(tangent_start, tangent_end, 3., physical=True)
            tip = self.planner.point(arm)
            h = 1e-5
            jac = np.column_stack([(self.planner.point(arm + change) - tip) / h
                                   for change in np.eye(len(arm)) * h])
            tangent = np.r_[self.yield_controller.tangent, 0.]
            self.retreat_direction = np.linalg.pinv(jac, rcond=1e-4) @ tangent
            if np.linalg.norm(jac @ self.retreat_direction - tangent) > .05:
                self.stop('SO-101 approach stopped: insufficient retreat authority')
                return
            self.status(f'Physical UR5e contact during transfer: retreating ({peak:.2f} N peak)')

        if self.backout_end is not None:
            self.progress = max(self.backout_end, self.progress - .016 * dt)
            command = self.command_at(self.progress)
            if self.progress <= self.backout_end and np.max(abs(arm - command)) < .012:
                _, full_margin = self.planner.clearance(arm, jaw)
                if full_margin >= .018:
                    self.stop(APPROACH_CONTACT_COMPLETE)
                    return
        elif self.yield_controller is None:
            speed = .0015 if self.progress >= self.slow_at else .012
            if np.linalg.norm(self.planner.point(command) - self.planner.point(arm)) < .002:
                self.progress = min(self.arc[-1], self.progress + speed * dt)
            command = self.command_at(self.progress)
            if self.progress >= self.arc[-1] and np.max(abs(arm - command)) < .012:
                self.stop('SO-101 approach test ended before descent without UR5e contact')
                return
        else:
            control = self.yield_controller
            control.step_contact(motor_xy, contact_xy, peak, dt, stamp)
            command = self.contact_anchor + self.retreat_direction * control.offset
            self.monitor.force_control.update(parallel_force=control.measured,
                                              ur5e_parallel_force=control.contact, xy_offset=control.offset)
            if stamp - control.started >= control.hold_s and stamp - control.last_hit >= .15:
                self.start_backout(arm, jaw)
                return
            if stamp - control.started >= 2.:
                self.stop('SO-101 approach stopped: UR5e contact did not release')
                return

        if stamp - self.started > 45.:
            self.stop('SO-101 approach stopped: transfer timed out')
            return
        command = np.clip(command, *self.planner.bounds)
        clearance, planned_margin = self.planner.clearance(command, jaw, allow_tool_contact=True, refine_margin=.015)
        if clearance < .00025 or planned_margin < .015:
            self.stop(f'SO-101 approach stopped: commanded clearance {1000 * clearance:.1f} mm, arm margin {1000 * planned_margin:.1f} mm')
            return
        self.monitor.force_control['ur5e_margin'] = margin
        self.target[self.arm_indices] = command
        self.robot.set_joint_position_targets(self.target[None, :])

    def command_at(self, progress):
        return np.array([np.interp(progress, self.arc, angles) for angles in self.commands.T])

    def start_backout(self, arm, jaw):
        prior = np.flatnonzero(self.arc <= self.progress - .002)
        for index in prior[::-1]:
            _, margin = self.planner.clearance(self.commands[index], jaw)
            if margin >= self.backout_margin:
                self.backout_end = self.arc[index]
                break
        if self.backout_end is None:
            self.stop('SO-101 stopped: no collision-clear backout waypoint found')
            return
        tip = self.planner.point(arm)
        nearest = int(np.argmin(np.linalg.norm(self.command_points[prior] - tip, axis=1)))
        self.progress = self.arc[prior[nearest]]
        self.monitor.phase = 'approach_backout'
        self.monitor.force_control.clear()
        self.status('SO-101 contact released; following the cleared approach back to a detour start')


def check_transfer_contact(planner, route, arm, jaw, conflict):
    """Validate the guarded approach prefix and find a fully separated retreat waypoint."""
    joints, _, descent_start = route
    if (conflict['phase'] != 'transfer' or conflict['waypoint'] >= descent_start
            or conflict['so101_link'] not in ('gripper_link', 'moving_jaw_so101_v1_link')
            or not conflict['ur5e_link'].endswith('_finger_pad')):
        raise ValueError('The first overlap does not leave room for an approach jaw contact')
    last = min(descent_start, conflict['waypoint'] + 5)
    commands = np.vstack((arm, joints[:last + 1]))
    for start, end in zip(commands, commands[1:]):
        for angles in np.linspace(start, end, 5)[1:]:
            table, clearance = planner.clearance(angles, jaw, allow_tool_contact=True, refine_margin=UR5E_MARGIN)
            if table < .00025 or clearance < UR5E_MARGIN:
                raise ValueError('The approach would bring another link inside its clearance limit')
    prefix_end = max(0, conflict['waypoint'] - 1)
    backout = next((angles for angles in commands[:prefix_end][::-1]
                    if planner.clearance(angles, jaw)[1] >= SO101ApproachContact.backout_margin), None)
    if backout is None:
        raise ValueError('There is no cleared waypoint to retreat to')
    return backout


def plan_recovery(planner, nominal_joints, nominal_points, descent_start, arm, jaw):
    planner.check(arm, jaw)
    surface_start = SO101AdmittanceTrace.surface_start(planner.surface, nominal_points, descent_start)
    # Reuse the original same-line posture wherever it leaves room for
    # force-control offsets and tracking error around the held UR5e.
    first = surface_start
    for i in range(surface_start, len(nominal_joints)):
        if planner.clearance(nominal_joints[i], jaw)[1] < .024:
            first = i + 1
    accumulated = np.r_[0., np.cumsum(np.linalg.norm(np.diff(nominal_points[:, :2], axis=0), axis=1))]
    last_error = 'No remaining same-line segment with at least 20 mm of travel'
    last_attempt = -np.inf
    for i in range(first, len(nominal_joints)):
        if accumulated[-1] - accumulated[i] < .020:
            break
        if accumulated[i] - last_attempt < .005:
            continue
        last_attempt = accumulated[i]
        try:
            joints, points, descent = planner.approach_to_line(nominal_points[i], arm, jaw, nominal_joints[i])
            joints = np.vstack((joints, nominal_joints[i + 1:]))
            points = np.vstack((points, nominal_points[i + 1:]))
            planner.check_path(jaw, np.vstack((arm, joints)))
            return (joints, points, descent), accumulated[i] - accumulated[surface_start]
        except ValueError as error:
            last_error = str(error)
    raise ValueError(f'No safe detour to the same reference line: {last_error}')


def configure_robotiq_contact_material(stage, robot_root):
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, '/World/UR5eTestFingerCompliance')
    properties = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    properties.CreateStaticFrictionAttr(.25)
    properties.CreateDynamicFrictionAttr(.20)
    properties.CreateRestitutionAttr(0.)
    compliant = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    compliant.CreateCompliantContactStiffnessAttr(2400.)
    compliant.CreateCompliantContactDampingAttr(40.)
    colliders = [prim for prim in stage.Traverse()
                 if str(prim.GetPath()).startswith(str(robot_root) + '/')
                 and 'robotiq_' in str(prim.GetPath())
                 and prim.HasAPI(UsdPhysics.CollisionAPI)]
    if not colliders:
        raise ValueError('No Robotiq colliders found for the physical contact test')
    saved = []
    for prim in colliders:
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        binding = api.GetDirectBindingRel('physics')
        previous = binding.GetTargets() if binding else []
        api.Bind(material, materialPurpose='physics')
        saved.append((api.GetDirectBindingRel('physics'), previous))
    print(f'Compliant contact configured on {len(colliders)} Robotiq colliders', flush=True)
    return saved
