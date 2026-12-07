"""Export a high-resolution SO-101 recording with synchronized English plots."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from fabric_overlay import project_world
from so101_trace import JOINTS, TracePlanner

from so101_video_overlay import telemetry_plot_data, contact_plot_data, WINDOW

SCALE = 4 / 3
SIZE = (2560, 1200)
ZOOM = 1.95
ZOOM_RAMP_S = 2.2


def px(value):
    return round(value * SCALE)


CAMERA = tuple(map(px, (16, 18, 1152, 864)))
BG = (12, 18, 27)
CARD = (24, 35, 48)
GRID = (62, 78, 98)
INK = (239, 245, 251)
MUTED = (173, 192, 209)
BLUE = (86, 194, 249)
ORANGE = (255, 169, 101)
GREEN = (138, 221, 151)
PINK = (255, 128, 168)
VIOLET = (207, 167, 253)
GOLD = (255, 221, 114)
COLORS = (BLUE, ORANGE, GREEN, PINK, VIOLET, GOLD)
FONTS = {size: ImageFont.truetype('DejaVuSans.ttf', px(size))
         for size in (12, 14, 16, 18, 20)}
FONTS[26] = ImageFont.truetype('DejaVuSans-Bold.ttf', px(26))

SCENARIO_TITLES = {
    'single': 'SO-101 Reference-Line Trace',
    'obstructed': 'SO-101 Trace with UR5e Obstruction',
}
PHASES = {
    'fabric_trace': 'SO-101 approach / descent',
    'approach_contact_test': 'Approach toward fixed UR5e',
    'approach_backout': 'SO-101 retreat',
    'replanning_after_contact': 'SO-101 replanning',
    'resumed_tabletop_trace': 'SO-101 approach / descent',
}


def label(draw, xy, message, size=16, color=INK, anchor='lt'):
    draw.text(tuple(map(px, xy)), message, font=FONTS[size], fill=color, anchor=anchor)


def scale_slice(top, bottom, left, right):
    return np.s_[px(top):px(bottom), px(left):px(right)]


def line(draw, coords, color, width=1):
    draw.line(tuple(map(px, coords)), fill=color, width=px(width))


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return [{key: value if key == 'phase' else float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]


@dataclass
class Panel:
    title: str
    location: tuple
    curves: list
    colors: tuple
    legend: tuple = ()
    center: float | None = None
    fallback: tuple = (-1., 1.)
    unsigned: bool = False
    primary: bool = False

    def axis(self, visible):
        finite = [values[visible][np.isfinite(values[visible])] for values, _, _ in self.curves]
        nonempty = [values for values in finite if len(values)]
        if not nonempty:
            return self.fallback
        low = min(values.min() for values in nonempty)
        high = max(values.max() for values in nonempty)
        span = high - low
        quantum = .1 if span > 8 else .01
        padding = max(.05 * span, quantum)
        lower = np.floor((low - padding) / quantum) * quantum
        upper = np.ceil((high + padding) / quantum) * quantum
        if self.center is not None:
            radius = max(self.center - lower, upper - self.center)
            lower, upper = self.center - radius, self.center + radius
        if self.unsigned:
            lower = 0.
        return lower, upper

    def setup(self, draw, visible):
        self.limits = self.axis(visible)
        x, y, w, h = self.location
        self.bounds = (x + 51, y + (90 if self.primary else 58), x + w - 12, y + h - 25)
        left, top, right, bottom = self.bounds
        self.bounds = tuple(map(px, self.bounds))
        draw.rounded_rectangle(tuple(map(px, (x, y, x + w, y + h))), radius=px(11), fill=CARD)
        label(draw, (x + 14, y + 11), self.title, 20 if self.primary else 16)
        if self.legend:
            cursor = x + 14
            for name, color in zip(self.legend, self.colors):
                line(draw, (cursor, y + 42, cursor + 12, y + 42), color, width=3)
                label(draw, (cursor + 17, y + 35), name, 14, MUTED)
                if self.primary:
                    cursor += 134
                else:
                    cursor += round(draw.textlength(name, font=FONTS[14]) / SCALE) + 34
        for fraction in (0., .25, .5, .75, 1.):
            xx = round(left + fraction * (right - left))
            line(draw, (xx, top, xx, bottom), GRID)
        lower, upper = self.limits
        for fraction in (0., .5, 1.):
            yy = round(top + fraction * (bottom - top))
            line(draw, (left, yy, right, yy), GRID)
            value = upper + fraction * (lower - upper)
            precision = 1 if upper - lower >= 4 else 2
            label(draw, (left - 6, yy), f'{value:.{precision}f}', 12, MUTED, 'rm')
        if self.center is not None and not self.primary:
            yy = round(top + (upper - self.center) / (upper - lower) * (bottom - top))
            for xx in range(left, right, 12):
                line(draw, (xx, yy, min(xx + 6, right), yy), MUTED)
        label(draw, (left, bottom + 4), '−10 s', 12, MUTED)
        label(draw, (right, bottom + 4), '0 s', 12, MUTED, 'rt')

    def plot(self, frame, times, window, now):
        left, top, right, bottom = self.bounds
        region = frame[top:bottom + 1, left:right + 1]
        xs = np.clip((times - (now - WINDOW)) / WINDOW, 0., 1.) * (right - left)
        lower, upper = self.limits
        for (series, _, dashed), color in zip(self.curves, self.colors):
            values = series[window]
            valid = np.flatnonzero(np.isfinite(values))
            for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
                if len(run) < 2:
                    continue
                ys = (upper - values[run]) / (upper - lower) * (bottom - top)
                points = np.rint(np.column_stack((xs[run], ys))).astype(np.int32)
                if dashed:
                    for i in range(0, len(points) - 1, 10):
                        cv2.polylines(region, [points[i:i + 6]], False, color, px(2), cv2.LINE_AA)
                else:
                    cv2.polylines(region, [points], False, color, px(2), cv2.LINE_AA)


def layout(groups, obs, truth, scenario):
    if scenario == 'obstructed':
        fx, retreat = contact_plot_data(obs, truth)
        lateral = Panel('UR5e contact force (N)', (1190, 450, 351, 141), fx, (GREEN, BLUE, GOLD),
                        ('Fx', 'Fy', 'Along path'), center=0.)
        offset = Panel('Retreat command (mm)', (1553, 752, 351, 130), retreat, (GREEN,),
                       ('Commanded offset',), center=0., fallback=(-1., 1.))
    else:
        fx_fy = [(np.array([row[key] for row in truth]), color, False)
                 for key, color in (('truth_normal_fx_n', GREEN), ('truth_normal_fy_n', BLUE))]
        gap = 1000. * np.array([row['tip_table_gap_m'] for row in obs])
        lateral = Panel('Table contact force XY (N)', (1190, 450, 351, 141), fx_fy, (GREEN, BLUE),
                        ('Fx', 'Fy'), center=0.)
        offset = Panel('Tip-to-table clearance (mm)', (1553, 752, 351, 130), [(gap, GREEN, False)], (GREEN,),
                       ('Tip − table',), center=0.)
    return [
        Panel('Vertical contact force Fz (N)', (1190, 92, 714, 196), groups[3],
              (GREEN, BLUE, ORANGE, VIOLET, GOLD),
              ('Motor estimate', 'PhysX', 'Wrist force', 'Force feedback', 'Target'),
              center=1., primary=True),
        Panel('Force estimation error (N)', (1190, 299, 351, 141), groups[4], (PINK, ORANGE),
              ('Motor − PhysX', 'Wrist − PhysX'), center=0.),
        Panel('World Z position (mm)', (1553, 299, 351, 141), groups[5], (GREEN, GOLD, BLUE),
              ('Tip', 'Command', 'Table')),
        lateral,
        Panel('Z tracking error (mm)', (1553, 450, 351, 141), groups[6], (GREEN,),
              ('Tip − command',), center=0.),
        Panel('Motor current (A)', (1190, 601, 351, 141), groups[0], COLORS,
              ('1', '2', '3', '4', '5', '6'), unsigned=True),
        Panel('Estimated joint torque (N·m)', (1553, 601, 351, 141), groups[2], COLORS,
              ('1', '2', '3', '4', '5', '6'), center=0.),
        Panel('Signed motor load (% PWM)', (1190, 752, 351, 130), groups[1], COLORS,
              ('1', '2', '3', '4', '5', '6'), center=0.),
        offset,
    ]


def finite_value(row, key):
    value = row.get(key, np.nan)
    return f'{value:.2f} N' if np.isfinite(value) else '—'


def tracking_path(metadata, settings, obs, truth, times):
    target = np.array([row['force_target_n'] for row in obs])
    force = np.array([row['truth_normal_fz_n'] for row in truth])
    loaded = np.flatnonzero((target > 0) & (force >= .5))
    runs = np.split(loaded, np.flatnonzero(np.diff(loaded) > 1) + 1)
    first = next((run[0] for run in runs if len(run) and times[run[-1]] - times[run[0]] >= .10), None)
    if first is None:
        raise ValueError('No sustained tabletop contact in synchronized telemetry')
    touch_time = times[first]
    q = np.array([[row[f'{joint}_position_rad'] for joint in JOINTS] for row in obs[first:]])
    planner = TracePlanner(None, np.asarray(settings['mount']))
    tips = np.asarray([planner.point(sample) for sample in q])
    calibration = metadata['camera_calibration']
    pixels = project_world(tips, np.asarray(calibration['world_from_camera']),
                           np.asarray(calibration['intrinsics']))
    resolution = np.asarray(metadata['resolution'])
    if not (np.isfinite(pixels).all() and ((pixels >= 0) & (pixels < resolution)).all()):
        raise ValueError('The SO-101 contact point leaves the recording camera view')
    sigma = .22 / np.median(np.diff(times[first:]))
    smooth_pixels = gaussian_filter1d(pixels, sigma, axis=0, mode='nearest')
    return touch_time, times[first:], smooth_pixels


def closeup(bgr, phase, target_pixel, height, width):
    source_h, source_w = bgr.shape[:2]
    if phase <= 0.:
        return cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    zoom = 1. + (ZOOM - 1.) * phase
    crop_size = np.array([source_w, source_h], dtype=float) / zoom
    center = (1. - phase) * np.array([source_w / 2, source_h / 2]) + phase * target_pixel
    corner = np.clip(center - crop_size / 2, 0, np.array([source_w, source_h]) - crop_size)
    span = np.asarray([width, height]) / crop_size
    warp = np.array([[span[0], 0., -corner[0] * span[0]], [0., span[1], -corner[1] * span[1]]])
    return cv2.warpAffine(bgr, warp, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Raw high-resolution MP4 with its matching camera JSON')
    parser.add_argument('telemetry', type=Path, help='Matching run directory containing the telemetry CSVs')
    parser.add_argument('--scenario', required=True, choices=tuple(SCENARIO_TITLES))
    parser.add_argument('--preview-dir', type=Path, help='Write sample frames here instead of encoding video')
    args = parser.parse_args()

    metadata = json.loads(args.source.with_suffix('.json').read_text())
    obs = read_rows(args.telemetry / 'motor_observations.csv')
    truth = read_rows(args.telemetry / 'physx_truth.csv')
    times, groups = telemetry_plot_data(obs, truth, combined_approach=True)
    if not np.array_equal(times, [row['simulation_s'] for row in truth]) or np.any(np.diff(times) <= 0):
        raise ValueError('The observation and PhysX CSVs must have the same increasing simulation times')
    if metadata['reason'] != 'SO-101 inset trace complete':
        raise ValueError(f'Unfinished simulation: {metadata["reason"]}')
    ur_peaks = np.array([row['ur5e_truth_peak_n'] for row in truth])
    phases = np.array([row['phase'] for row in obs])
    impact_time = None
    peak_seen = np.maximum.accumulate(np.nan_to_num(ur_peaks))
    if args.scenario == 'obstructed':
        hits = np.flatnonzero((ur_peaks >= .12) & (phases == 'approach_contact_test'))
        if hits.size:
            impact_time = times[hits[0]]
            print(f'UR5e contact at source {impact_time - metadata["simulation_start"]:.2f} s, '
                  f'peak {np.nanmax(ur_peaks):.3f} N')
    settings = json.loads((args.telemetry / 'settings.json').read_text())
    touch_time, tracking_times, smoothed_pixels = tracking_path(metadata, settings, obs, truth, times)
    start = metadata['simulation_start']
    fps = metadata['fps']
    count = metadata['frames']
    playback_frames = start + np.arange(count) / fps
    fraction = np.clip((playback_frames - touch_time) / ZOOM_RAMP_S, 0., 1.)
    zoom_phase = fraction**2 * (3. - 2. * fraction)
    centers = np.column_stack([np.interp(playback_frames, tracking_times, smooth) for smooth in smoothed_pixels.T])
    print(f'First sustained contact at source {touch_time - start:.2f} s, playback {(touch_time - start) / 4:.2f} s')
    visible = (times >= start - WINDOW) & (times <= start + (count - 1) / fps + 1e-7)
    panels = layout(groups, obs, truth, args.scenario)

    static_image = Image.new('RGB', SIZE, BG)
    static_draw = ImageDraw.Draw(static_image)
    label(static_draw, (1190, 16), SCENARIO_TITLES[args.scenario], 26)
    label(static_draw, (1892, 24), '4× speed', 18, GOLD, 'rt')
    for panel in panels:
        panel.setup(static_draw, visible)
    base = np.asarray(static_image).copy()

    def render(bgr, i):
        now = start + i / fps
        first = np.searchsorted(times, now - WINDOW, side='left')
        end = np.searchsorted(times, now + 1e-7, side='right')
        window = slice(first, end)
        a = obs[end - 1] if end else {}
        b = truth[end - 1] if end else {}
        canvas = base.copy()
        x, y, w, h = CAMERA
        frame = closeup(bgr, zoom_phase[i], centers[i], h, w)
        canvas[y:y + h, x:x + w] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for panel in panels:
            panel.plot(canvas, times[window], window, now)

        header_region = scale_slice(54, 88, 1188, 1906)
        header = Image.fromarray(canvas[header_region])
        header_draw = ImageDraw.Draw(header)
        state = PHASES.get(a.get('phase'), SCENARIO_TITLES[args.scenario])
        if a.get('phase') == 'approach_contact_test' and impact_time is not None and now >= impact_time:
            state = 'UR5e contact / SO-101 yielding'
        if np.isfinite(a.get('force_target_n', np.nan)):
            state = 'Tabletop trace / contact tracking' if zoom_phase[i] > 0. else 'Tabletop trace / 1 N admittance'
        label(header_draw, (2, 4), state, 16, GREEN)
        label(header_draw, (704, 5), f'Source {i / fps:.2f} s   ·   10 s simulation window', 14, MUTED, 'rt')
        canvas[header_region] = np.asarray(header)

        if impact_time is not None and now >= impact_time and end:
            peak_region = scale_slice(458, 480, 1413, 1538)
            peak_card = Image.fromarray(canvas[peak_region])
            label(ImageDraw.Draw(peak_card), (119, 4), f'Peak {peak_seen[end - 1]:.3f} N', 12, GOLD, 'rt')
            canvas[peak_region] = np.asarray(peak_card)

        metrics_region = scale_slice(145, 172, 1190, 1904)
        metrics = Image.fromarray(canvas[metrics_region])
        metrics_draw = ImageDraw.Draw(metrics)
        for j, (row, field) in enumerate(((a, 'fz_n'), (b, 'truth_normal_fz_n'),
                                          (b, 'wrist_fz_n'), (a, 'force_feedback_n'),
                                          (a, 'force_target_n'))):
            label(metrics_draw, (31 + 134 * j, 0), finite_value(row, field), 18)
        canvas[metrics_region] = np.asarray(metrics)
        return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    capture = cv2.VideoCapture(str(args.source))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == count
    assert capture.get(cv2.CAP_PROP_FPS) == fps
    assert [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))] == metadata['resolution']
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        times_to_review = [('overview', max(start, touch_time - 3)), ('early', touch_time + 3),
                           ('middle', (touch_time + playback_frames[-1]) / 2),
                           ('finish', playback_frames[-1] - .10)]
        if impact_time is not None:
            times_to_review.append(('impact', impact_time + .15))
        for name, timestamp in times_to_review:
            i = min(count - 1, max(0, round((timestamp - start) * fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = capture.read()
            assert ok
            image = cv2.resize(render(frame, i), (1280, 600), interpolation=cv2.INTER_AREA)
            output = args.preview_dir / f'{args.scenario}_{name}.jpg'
            if not cv2.imwrite(str(output), image):
                raise OSError(f'Could not write {output}')
        capture.release()
        return

    filename = 'so101_single_reference_line_4x_en.mp4' if args.scenario == 'single' else 'so101_ur5e_obstruction_4x_en.mp4'
    target = args.source.with_name(filename)
    pending = target.with_suffix('.partial.mp4')
    export_fps = int(fps * 2)
    writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*'mp4v'), export_fps, SIZE)
    assert writer.isOpened()
    chosen = list(range(0, count, 2))
    chosen[-1] = count - 1
    selected = set(chosen)
    output_count = 0
    try:
        for i in range(count):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f'Failed to read source frame {i}')
            if i in selected:
                writer.write(render(frame, i))
                output_count += 1
    finally:
        capture.release()
        writer.release()
    assert output_count == (count + 1) // 2
    review = cv2.VideoCapture(str(pending))
    assert review.isOpened()
    assert review.get(cv2.CAP_PROP_FPS) == export_fps
    assert int(review.get(cv2.CAP_PROP_FRAME_COUNT)) == output_count
    for index in (0, output_count // 2, output_count - 1):
        review.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = review.read()
        assert ok and frame.shape == (SIZE[1], SIZE[0], 3)
    review.release()
    pending.replace(target)
    print(f'{target}\n{output_count} frames, {export_fps} fps, {output_count / export_fps:.2f} s')


if __name__ == '__main__':
    main()
