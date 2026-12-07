"""Full SO-101 recording layout, separate from the D435 perception image."""
import cv2
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from so101_admittance import SO101AdmittanceTrace
from so101_monitor_ui import COLORS
from so101_motor import MOTORS


FRAME_SIZE = (1600, 1120)
CONTACT_FRAME_SIZE = (1600, 1280)
BACKGROUND = (12, 19, 29)
INK = (238, 244, 252)
MUTED = (167, 180, 195)
PANEL = (27, 37, 49)
GRID = (62, 75, 90)
WINDOW = 10.
CUTOFF = 4.
FORCE_TARGET_N = SO101AdmittanceTrace.force_target
PLOT_CENTERS = (None, 0., 0., FORCE_TARGET_N, 0., None, 0.)
DEFAULT_PLOT_LIMITS = ((0., 3.), (-100., 100.), (-3., 3.), (FORCE_TARGET_N - 5., FORCE_TARGET_N + 5.),
                       (-6., 6.), (20., 70.), (-2., 2.))
PLOT_LAYOUT = tuple((15 + 158 * i, 706, 1584) for i in range(5)) + ((962, 18, 792), (962, 808, 1584))
PLOT_TITLES = (
    'Reported motor current (A)',
    'Estimated load (% signed PWM)',
    'Current-derived joint torque (N m)',
    f'Fz (N) | motor green / wrist orange / PhysX blue / {FORCE_TARGET_N:g} N target yellow / feedback purple',
    'Fz error (N): pink motor minus truth / orange wrist minus truth',
    'World Z (mm) | green tip / yellow command / blue table',
    'Z tracking error (mm) | tip minus command / ideal 0 mm',
)
APPROACH_PHASE_LABELS = {
    'ur5e_folding': 'UR5e fabric fold | SO-101 parked',
    'planning_post_fold': 'UR5e holding | planning SO-101 approach',
    'approach_contact_test': 'Approach and first contact',
    'approach_backout': 'Retreat from UR5e',
    'replanning_after_contact': 'Planning a clear route to the reference line',
    'resumed_tabletop_trace': 'Detour and vertical descent',
}


def text(image, label, x, y, color=INK, scale=.47):
    cv2.putText(image, str(label), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def number(value, decimals=2):
    return f'{value:.{decimals}f}' if np.isfinite(value) else 'N/A'


def smooth(series, sos):
    result = series.copy()
    if sos is None:
        return result
    good = np.flatnonzero(np.isfinite(series))
    for run in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
        if len(run):
            values = series[run]
            result[run] = sosfilt(sos, values, zi=sosfilt_zi(sos) * values[0])[0]
    return result


def draw_plot(canvas, y, title, times, curves, now, *, limits, center, panel_x, panel_right):
    left, right, top, bottom = panel_x + 40, panel_right - 14, y + 30, y + 126
    cv2.rectangle(canvas, (panel_x, y), (panel_right, y + 150), PANEL, -1)
    text(canvas, title, panel_x + 13, y + 19, scale=.51)
    lower, upper = limits
    if any(np.any((values < lower) | (values > upper)) for values, _, _ in curves):
        text(canvas, 'Out of range', panel_right - 114, y + 19, MUTED, .40)
    for frac in np.linspace(0., 1., 5):
        x = round(left + frac * (right - left))
        cv2.line(canvas, (x, top), (x, bottom), GRID, 1)
        text(canvas, f'{(frac-1)*WINDOW:g}', x - 10, bottom + 15, MUTED, .33)
    decimals = 2 if upper - lower < 10. else 1
    for frac in (0., .5, 1.):
        yy = round(top + frac * (bottom - top))
        cv2.line(canvas, (left, yy), (right, yy), GRID, 1)
        text(canvas, number(upper + frac * (lower - upper), decimals), panel_x + 3, yy + 4, MUTED, .35)
    if center is not None and lower <= center <= upper:
        guide_y = round(top + (upper - center) / (upper - lower) * (bottom - top))
        guide_color = COLORS[5] if center == FORCE_TARGET_N else MUTED
        for x in range(left, right, 15):
            cv2.line(canvas, (x, guide_y), (min(x + 9, right), guide_y), guide_color, 1, cv2.LINE_AA)
    plot = canvas[top:bottom + 1, left:right + 1]
    xs = np.clip((times - now + WINDOW) / WINDOW, 0., 1.) * (right - left)
    for values, color, dashed in curves:
        valid = np.flatnonzero(np.isfinite(values))
        for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
            if len(run) < 2:
                continue
            ys = (upper - values[run]) / (upper - lower) * (bottom - top)
            points = np.column_stack((xs[run], ys)).astype(np.int32)
            if dashed:
                for i in range(0, len(points) - 1, 12):
                    cv2.polylines(plot, [points[i:i+7]], False, color, 2, cv2.LINE_AA)
            else:
                cv2.polylines(plot, [points], False, color, 2, cv2.LINE_AA)


def telemetry_plot_data(obs, truth, *, combined_approach=False):
    times = np.array([row['simulation_s'] for row in obs], dtype=float)
    rate = 1. / np.median(np.diff(times)) if len(times) > 2 and np.all(np.diff(times) > 0) else 0.
    sos = butter(2, CUTOFF, fs=rate, output='sos') if rate > 2 * CUTOFF else None

    def channel(rows, field):
        return smooth(np.array([row.get(field, np.nan) for row in rows], dtype=float), sos)

    groups = [[(channel(obs, f'{joint}_{key}'), color, False) for joint, color in zip(MOTORS, COLORS)]
              for key in ('reported_current_a', 'estimated_load_pct', 'torque_nm')]
    # The low-pass filter can undershoot zero, while the reported current is an unsigned magnitude.
    groups[0] = [(np.maximum(values, 0.), color, dashed) for values, color, dashed in groups[0]]
    estimate = channel(obs, 'fz_n')
    normal = channel(truth, 'truth_normal_fz_n')
    wrist = channel(truth, 'wrist_fz_n')
    groups.extend([[(estimate, COLORS[2], False), (normal, COLORS[0], True),
                    (wrist, COLORS[1], False),
                    (channel(obs, 'force_feedback_n'), COLORS[4], False)],
                   [(estimate - normal, COLORS[3], False), (wrist - normal, COLORS[1], False)]])
    if combined_approach:
        target = np.array([row.get('force_target_n', np.nan) for row in obs])
        target = np.where(np.isfinite(target), target, 0.)
        groups[3].append((target, COLORS[5], True))
    z_fields = ('tip_world_z_m', 'command_world_z_m', 'table_world_z_m')
    z_colors = (COLORS[2], COLORS[5], COLORS[0])
    groups.append([(1000. * np.array([row.get(field, np.nan) for row in obs]), color, i > 0)
                   for i, (field, color) in enumerate(zip(z_fields, z_colors))])
    tip_z, command_z = (curve[0] for curve in groups[-1][:2])
    groups.append([(tip_z - command_z, COLORS[2], False)])
    return times, groups


def draw_telemetry_plots(canvas, obs, truth, now, *, limits=DEFAULT_PLOT_LIMITS, approach_only=False, combined_approach=False):
    times, groups = telemetry_plot_data(obs, truth, combined_approach=combined_approach)
    canvas[962:1113, 793:808] = BACKGROUND
    for (y, x, right), title, curves, bounds, center in zip(PLOT_LAYOUT, PLOT_TITLES, groups, limits, PLOT_CENTERS):
        if approach_only and center == FORCE_TARGET_N:
            center = 0.
            bounds = (-6., 6.) if limits is DEFAULT_PLOT_LIMITS else bounds
            title = 'Fz (N) | motor green / wrist orange / table PhysX blue / free-space ideal 0 N'
        if combined_approach and center == FORCE_TARGET_N:
            center = None
            title = 'Fz (N) | motor green / wrist orange / table PhysX blue / phase target yellow'
        draw_plot(canvas, y, title, times, curves, now, limits=bounds, center=center, panel_x=x, panel_right=right)


def contact_plot_data(obs, truth):
    fx = np.array([row.get('ur5e_truth_fx_n', np.nan) for row in truth])
    fy = np.array([row.get('ur5e_truth_fy_n', np.nan) for row in truth])
    projected = np.array([row.get('ur5e_parallel_force_n', np.nan) for row in obs])
    retreat_mm = 1000 * np.array([row.get('force_xy_offset_m', np.nan) for row in obs])
    return ([(fx, COLORS[2], False), (fy, COLORS[0], False), (projected, COLORS[5], False)],
            [(retreat_mm, COLORS[2], False)])


def draw_contact_plots(canvas, obs, truth, now, *, limits=((-3., 3.), (-4., 4.))):
    times = np.array([row['simulation_s'] for row in obs])
    forces, retreat = contact_plot_data(obs, truth)
    draw_plot(canvas, 1122, 'UR5e contact (N) | raw Fx green / raw Fy blue / along-line yellow', times,
              forces, now, limits=limits[0], center=0., panel_x=18, panel_right=792)
    draw_plot(canvas, 1122, 'Along-line retreat (mm) | command green / ideal 0 mm', times,
              retreat, now, limits=limits[1], center=0., panel_x=808, panel_right=1584)


def draw_approach_phase(canvas, row):
    phase = APPROACH_PHASE_LABELS.get(row.get('phase'), '')
    target = row.get('force_target_n', np.nan)
    if np.isfinite(target):
        phase = f'Tabletop trace | {target:g} N admittance'
    text(canvas, phase, 18, 586, COLORS[5], .42)


def draw_recording_dashboard(rgb, monitor, now, *, tool_contact=False, approach_only=False,
                             combined_approach=False, title=None):
    width, height = CONTACT_FRAME_SIZE if tool_contact else FRAME_SIZE
    canvas = np.full((height, width, 3), BACKGROUND, np.uint8)
    canvas[67:571, 18:690] = cv2.resize(rgb, (672, 504))
    if title is None:
        title = 'SO-101 | Contact, detour and tabletop trace' if combined_approach else 'SO-101 | Fabric tracing'
    text(canvas, title, 18, 30, scale=.88)
    text(canvas, f'Simulation {now:.2f} s  |  10 s windows  |  4 Hz causal low-pass curves', 18, 52, MUTED)
    samples = [(a, b) for a, b in zip(monitor.rows, monitor.truth_rows)
               if now - WINDOW <= a['simulation_s'] <= now + 1e-7]
    obs, truth = zip(*samples) if samples else ((), ())
    draw_telemetry_plots(canvas, obs, truth, now, approach_only=approach_only, combined_approach=combined_approach)
    if tool_contact:
        draw_contact_plots(canvas, obs, truth, now)

    text(canvas, 'Motor identifiers and curve colours', 18, 600, MUTED)
    for i, (joint, color) in enumerate(zip(MOTORS, COLORS)):
        text(canvas, f'{i+1} {joint.replace("_", " ")}', 18 + (i % 3) * 218, 625 + (i // 3) * 23, color)
    a, b = (obs[-1], truth[-1]) if obs else ({}, {})
    get = lambda row, key: number(row.get(key, np.nan))
    if combined_approach:
        draw_approach_phase(canvas, a)

    text(canvas, f'Fz motor {get(a,"fz_n")} N  |  Wrist tared {get(b,"wrist_fz_n")} N  |  PhysX {get(b,"truth_normal_fz_n")} N',
         18, 681, scale=.53)
    text(canvas, f'Wrist raw Z {get(b,"wrist_raw_reaction_fz_n")} N  |  Motor/wrist difference {get(b,"estimated_minus_wrist_fz_n")} N',
         18, 705)
    text(canvas, f'Table normal Fx/Fy {get(b,"truth_normal_fx_n")} / {get(b,"truth_normal_fy_n")} N  |  Motor Fx/Fy {get(a,"fx_n")} / {get(a,"fy_n")} N',
         18, 729, MUTED, .43)
    if np.isfinite(a.get('ur5e_margin_m', np.nan)):
        margin = number(1000 * a['ur5e_margin_m'])
        retreat = number(1000 * a['force_xy_offset_m'])
        label, key = (('contact', 'ur5e_parallel_force_n') if tool_contact
                      else ('virtual', 'ur5e_virtual_force_n'))
        text(canvas, f'UR5e margin {margin} mm  |  motor along {get(a,"force_parallel_n")} N'
             f'  |  {label} {get(a,key)} N  |  XY {retreat} mm', 18, 747, COLORS[5], .43)
        if tool_contact:
            text(canvas, f'UR5e contact Fx/Fy {get(b,"ur5e_truth_fx_n")} / {get(b,"ur5e_truth_fy_n")} N'
                 f'  |  peak {get(b,"ur5e_truth_peak_n")} N', 18, 815, MUTED, .43)
    text(canvas, f'Acq {get(a,"acquisition_hz")} Hz sim / {get(a,"wall_acquisition_hz")} Hz wall  |  Estimate {get(a,"estimation_hz")} Hz',
         18, 765, MUTED)
    text(canvas, f'Compute {get(a,"estimation_latency_ms")} ms  |  Missed samples {get(a,"acquisition_missed")}',
         18, 789, MUTED)
    if np.isfinite(a.get('force_target_n', np.nan)):
        text(canvas, f'Admittance target {get(a,"force_target_n")} N  |  feedback {get(a,"force_feedback_n")} N  |  Z offset '
             f'{number(a.get("force_z_offset_m", np.nan) * 1000)} mm', 18, 878, COLORS[5])
    if np.isfinite(a.get('tip_world_z_m', np.nan)):
        def mm(key):
            return number(1000 * a.get(key, np.nan), 3)

        text(canvas, f'World Z (mm)  |  Tip {mm("tip_world_z_m")}  |  Command {mm("command_world_z_m")}'
             f'  |  Table {mm("table_world_z_m")}', 18, 908, INK)
        text(canvas, f'Tip minus table {mm("tip_table_gap_m")} mm', 18, 933, MUTED)
    for label, key, color, yy in (('Motor error', 'fz_error_n', COLORS[3], 828),
                                  ('Wrist error', 'wrist_error_n', COLORS[1], 852)):
        errors = np.array([row.get(key, np.nan) for row in truth])
        good = errors[np.isfinite(errors)]
        metrics = (f'MAE {number(np.mean(abs(good)))}  RMSE {number(np.sqrt(np.mean(good**2)))}  max {number(max(abs(good)))}'
                   if len(good) else 'MAE / RMSE / max: N/A')
        text(canvas, f'{label} {get(b,key)} N  |  {metrics} (raw, last 10 s)', 18, yy, color, .43)

    columns = ('Irep A','Iint A','V','Load%','Raw','Goal','Servo','Pos','Err','Vel','Acc',
               'Tau','Out','Grav','Fric','Dyn','Ext')
    keys = ('reported_current_a','internal_current_a','motor_voltage_v','estimated_load_pct',
            'estimated_load_raw','target_rad','servo_target_rad','position_rad','position_error_rad',
            'velocity_rad_s','acceleration_rad_s2','torque_nm','output_torque_nm','gravity_nm',
            'friction_nm','inertia_coriolis_nm','external_nm')
    text(canvas, 'Raw joint samples  |  angle rad, speed rad/s, acceleration rad/s2, torque N m', 706, 824, MUTED)
    text(canvas, 'ID', 708, 844, MUTED, .35)
    for j, name in enumerate(columns):
        text(canvas, name, 739 + 49*j, 844, MUTED, .33)
    for i, (joint, color) in enumerate(zip(MOTORS, COLORS)):
        text(canvas, i+1, 708, 861+i*17, color, .4)
        for j, key in enumerate(keys):
            text(canvas, get(a, f'{joint}_{key}'), 739+49*j, 861+i*17, color, .34)
    return canvas
