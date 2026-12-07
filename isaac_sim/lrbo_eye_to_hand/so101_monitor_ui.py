"""Isaac omni.ui panel with synchronized scrolling plots."""
import time
from datetime import datetime

import cv2
import numpy as np

from so101_monitor import ExperimentWriter
from so101_motor import MOTORS


COLORS = ((0, 202, 255), (255, 153, 70), (120, 227, 120), (255, 102, 160), (224, 185, 255), (255, 223, 90))
TORQUES = ('torque_nm', 'gravity_nm', 'friction_nm', 'external_nm')
CHARTS = ('Motor current (A)', 'Estimated load (% PWM)', 'Joint torque (N m)',
          'Fz at jaw, world +Z (N)', 'Fz error (N)')


def draw_force_overlay(rgb, monitor, now, span=10.):
    """Composite a time-aligned Fz chart onto a copy of a camera frame."""
    image = np.ascontiguousarray(rgb).copy()
    width, height = 285, 125
    x, y = image.shape[1] - width - 10, image.shape[0] - height - 10
    panel = image[y:y + height, x:x + width]
    dark = np.full_like(panel, (20, 25, 31))
    cv2.addWeighted(panel, .2, dark, .8, 0, dst=panel)
    samples = [(row['simulation_s'], row['fz_n'], truth['truth_normal_fz_n'], truth.get('wrist_fz_n', np.nan))
               for row, truth in zip(monitor.rows, monitor.truth_rows)
               if now - span <= row['simulation_s'] <= now + 1e-7]
    data = np.asarray(samples).reshape(-1, 4)
    left, top, right, bottom = 35, 38, width - 10, height - 19
    canvas = np.ascontiguousarray(panel)
    white = (240, 240, 240)

    def label(value, point, color=white):
        cv2.putText(canvas, value, point, cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)

    def numeric(value):
        return f'{value:+.2f}' if np.isfinite(value) else 'N/A'

    last = data[-1, 1:] if len(data) else [np.nan] * 3
    label('Jaw Fz | world +Z (N)', (9, 14))
    label(f'Est {numeric(last[0])}', (9, 30), COLORS[2])
    label(f'Truth {numeric(last[1])}', (100, 30), COLORS[0])
    label(f'Wrist {numeric(last[2])}', (193, 30), COLORS[1])
    forces = data[:, 1:]
    valid = forces[np.isfinite(forces)]
    limit = max(.25, float(np.max(np.abs(valid), initial=0)) * 1.08)
    cv2.rectangle(canvas, (left, top), (right, bottom), (111, 119, 128), 1)
    zero = (top + bottom) // 2
    cv2.line(canvas, (left, zero), (right, zero), (75, 83, 93), 1)
    label(f'{limit:.1f}', (2, top + 10))
    label(f'{-limit:.1f}', (2, bottom))
    label(f'-{span:g} s', (left, height - 4))
    label('now', (right - 26, height - 4))
    xs = np.rint(left + np.clip((data[:, 0] - now + span) / span, 0, 1) * (right - left))
    for index, color in enumerate((COLORS[2], COLORS[0], COLORS[1])):
        values = forces[:, index]
        good = np.flatnonzero(np.isfinite(values))
        for run in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
            if not len(run):
                continue
            ys = np.rint(zero - values[run] / limit * (bottom - top) / 2)
            points = np.column_stack((xs[run], ys)).astype(np.int32)
            if index != 1:
                cv2.polylines(canvas, [points], False, color, 1, cv2.LINE_AA)
            else:
                stride = max(2, int(len(points) / 38))
                for k in range(0, len(points) - 1, 2 * stride):
                    cv2.polylines(canvas, [points[k:k + stride + 1]], False, color, 1, cv2.LINE_AA)
    panel[:] = canvas
    return image


class MonitorPanel:
    def __init__(self, ui, monitor, *, reset_simulation=None):
        self.monitor = monitor
        self.last_plot = self.last_numbers = -np.inf
        self.paused = False
        self.window = ui.Window('Motor & Force Monitoring', width=1000, height=840)
        self.provider = ui.ByteImageProvider()
        with self.window.frame:
            with ui.VStack(spacing=3):
                with ui.HStack(height=24):
                    ui.Label('Window (s)', width=80)
                    self.span = ui.ComboBox(1, '5', '10', '30', '60').model
                    self.current = ui.ComboBox(0, 'Reported current', 'Internal current').model
                    self.torque = ui.ComboBox(0, 'Current torque', 'Gravity', 'Friction', 'External residual').model
                    self.auto = ui.SimpleBoolModel(True)
                    ui.CheckBox(model=self.auto, width=24)
                    ui.Label('Auto Y', width=55)
                with ui.HStack(height=24):
                    self.visible = []
                    for i, name in enumerate(MOTORS):
                        ui.Label(f'{i+1} {name}', style={'color': self.ui_color(COLORS[i])})
                        flag = ui.SimpleBoolModel(True)
                        self.visible.append(flag)
                        ui.CheckBox(model=flag, width=22)
                with ui.HStack(height=24):
                    ui.Label('Manual Y limit ±', width=125)
                    self.limits = []
                    for name, value in zip(('A', '%', 'N m', 'Force N', 'Error N'), (3., 100., 2., 10., 5.)):
                        ui.Label(name, width=52)
                        model = ui.SimpleFloatModel(value)
                        self.limits.append(model)
                        ui.FloatField(model=model, width=70)
                    self.estimate_visible = ui.SimpleBoolModel(True)
                    self.truth_visible = ui.SimpleBoolModel(True)
                    self.error_visible = ui.SimpleBoolModel(True)
                    for label, model in (('Estimate', self.estimate_visible), ('Truth', self.truth_visible),
                                         ('Error', self.error_visible)):
                        ui.CheckBox(model=model, width=22)
                        ui.Label(label, width=54)
                with ui.HStack(height=24):
                    ui.Button('Pause plot', clicked_fn=lambda: setattr(self, 'paused', True))
                    ui.Button('Resume plot', clicked_fn=lambda: setattr(self, 'paused', False))
                    ui.Button('Clear plot', clicked_fn=self.clear)
                    ui.Button('Start recording', clicked_fn=self.start_recording)
                    ui.Button('Stop recording', clicked_fn=monitor.stop_recording)
                    ui.Button('Export visible CSV', clicked_fn=self.export)
                    if reset_simulation is not None:
                        ui.Button('Reset simulation', clicked_fn=reset_simulation)
                self.numbers = ui.Label('Waiting for motor samples', height=72, word_wrap=True)
                self.notice = ui.Label('', height=20)
                ui.ImageWithProvider(self.provider)

    @staticmethod
    def ui_color(rgb):
        r, g, b = rgb
        return 0xFF000000 | b << 16 | g << 8 | r

    def clear(self):
        self.monitor.rows.clear()
        self.monitor.truth_rows.clear()
        self.render()

    def start_recording(self):
        try:
            self.monitor.start_recording()
            self.notice.text = str(self.monitor.writer.folder)
        except OSError as error:
            self.notice.text = str(error)

    def export(self):
        if not self.monitor.rows:
            return
        span = (5, 10, 30, 60)[self.selected(self.span)]
        since = self.monitor.rows[-1]['simulation_s'] - span
        folder = self.monitor.root / ('visible_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        try:
            writer = ExperimentWriter(folder, self.monitor.settings | {'visible_window_s': span})
        except OSError as error:
            self.notice.text = str(error)
            return
        for obs, truth in zip(self.monitor.rows, self.monitor.truth_rows):
            if obs['simulation_s'] >= since:
                writer.push(obs, truth)
        writer.closed.set()
        self.monitor.retired_writers.append(writer)
        self.notice.text = str(folder)

    @staticmethod
    def selected(model):
        return model.get_item_value_model().as_int

    @staticmethod
    def fmt(value):
        return f'{value:.3f}' if np.isfinite(value) else 'N/A'

    def update(self):
        now = time.monotonic()
        if not self.window.visible:
            return
        if now - self.last_numbers >= .1 and self.monitor.rows:
            row, truth = self.monitor.rows[-1], self.monitor.truth_rows[-1]
            current = ('reported_current_a', 'internal_current_a')[self.selected(self.current)]
            motor = '  '.join(f'{i+1}: {self.fmt(row[f"{name}_{current}"])} A / '
                              f'{self.fmt(row[f"{name}_estimated_load_pct"])} % / '
                              f'{self.fmt(row[f"{name}_torque_nm"])} N m' for i, name in enumerate(MOTORS))
            self.numbers.text = (motor + '\n'
                f'World Z, {self.monitor.model.contact_link} | Fz {self.fmt(row["fz_n"])} N '
                f'/ truth normal {self.fmt(truth["truth_normal_fz_n"])} N | Estimated Fx, Fy, magnitude: N/A\n'
                f'Wrist Z (tared) {self.fmt(truth.get("wrist_fz_n", np.nan))} N | '
                f'Wrist minus truth {self.fmt(truth.get("wrist_error_n", np.nan))} N\n'
                f'Acquisition {self.fmt(row["acquisition_hz"])} Hz | Estimate {self.fmt(row["estimation_hz"])} Hz '
                f'/ {self.fmt(row["estimation_latency_ms"])} ms compute | '
                f'CSV dropped {self.monitor.writer.dropped if self.monitor.writer else 0}')
            if self.monitor.writer and self.monitor.writer.error:
                self.notice.text = self.monitor.writer.error
            self.last_numbers = now
        if not self.paused and now - self.last_plot >= 1 / 30:
            self.render()
            self.last_plot = now

    def render(self):
        canvas = np.full((590, 975, 4), (21, 26, 32, 255), dtype=np.uint8)
        span = (5, 10, 30, 60)[self.selected(self.span)]
        latest = self.monitor.rows[-1]['simulation_s'] if self.monitor.rows else 0.
        since = latest - span
        pairs = [(a, b) for a, b in zip(self.monitor.rows, self.monitor.truth_rows) if a['simulation_s'] >= since]
        obs, truth = zip(*pairs) if pairs else ((), ())
        times = np.array([row['simulation_s'] for row in obs])
        current = ('reported_current_a', 'internal_current_a')[self.selected(self.current)]
        groups = [[(np.array([row[f'{motor}_{key}'] for row in obs]), rgb, False)
                   for motor, rgb, flag in zip(MOTORS, COLORS, self.visible) if flag.as_bool]
                  for key in (current, 'estimated_load_pct', TORQUES[self.selected(self.torque)])]
        fz = [(np.array([a['fz_n'] for a in obs]), COLORS[2], False)] if self.estimate_visible.as_bool else []
        if self.truth_visible.as_bool:
            fz.append((np.array([b['truth_normal_fz_n'] for b in truth]), COLORS[0], True))
        fz.append((np.array([b.get('wrist_fz_n', np.nan) for b in truth]), COLORS[1], False))
        errors = np.array([b['fz_error_n'] for b in truth])
        wrist_errors = np.array([b.get('wrist_error_n', np.nan) for b in truth])
        groups.extend([fz, [(errors, COLORS[3], False), (wrist_errors, COLORS[1], False)]
                       if self.error_visible.as_bool else []])
        good = errors[np.isfinite(errors)]
        metric = (f'MAE {np.mean(abs(good)):.3f}  RMSE {np.sqrt(np.mean(good**2)):.3f}  Max {max(abs(good)):.3f}'
                  if good.size else 'MAE / RMSE / Max: N/A')
        for i, (label, curves) in enumerate(zip(CHARTS, groups)):
            y = 118 * i
            left, right, top, bottom = 58, 960, y + 22, y + 97
            label += (f' | pink estimate / orange wrist minus truth | last {span} s estimate: {metric}' if i == 4 else
                      ' | green estimate / blue dashed truth / orange wrist (tared)' if i == 3 else '')
            cv2.putText(canvas, label, (8, y + 16), cv2.FONT_HERSHEY_SIMPLEX, .46, (235, 235, 235, 255), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (left, top), (right, bottom), (89, 93, 99, 255), 1)
            finite = [abs(data[np.isfinite(data)]) for data, _, _ in curves]
            ymax = (max((float(values.max(initial=0)) for values in finite), default=0.) * 1.08
                    if self.auto.as_bool else self.limits[i].as_float)
            ymax = max(.01, ymax)
            cv2.putText(canvas, f'{ymax:.2f}', (2, top + 11), cv2.FONT_HERSHEY_SIMPLEX, .36, (210, 210, 210, 255), 1)
            cv2.putText(canvas, f'{-ymax:.2f}', (2, bottom), cv2.FONT_HERSHEY_SIMPLEX, .36, (210, 210, 210, 255), 1)
            for x in (left, right - 70):
                t = since if x == left else latest
                cv2.putText(canvas, f'{t:.1f} s', (x, bottom + 14), cv2.FONT_HERSHEY_SIMPLEX, .36, (210, 210, 210, 255), 1)
            xs = (left + (times - since) / span * (right - left)).astype(int)
            for values, rgb, dashed in curves:
                indices = np.flatnonzero(np.isfinite(values))
                runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
                for run in runs:
                    if len(run) < 2:
                        continue
                    ys = ((top + bottom) / 2 - np.clip(values[run] / ymax, -1, 1) * (bottom-top) / 2).astype(int)
                    points = np.column_stack((xs[run], ys)).astype(np.int32)
                    color = (*rgb, 255)
                    if dashed:
                        stride = max(2, len(points) // 200)
                        for k in range(0, len(points) - 1, 2 * stride):
                            cv2.polylines(canvas, [points[k:k+stride+1]], False, color, 1, cv2.LINE_AA)
                    else:
                        cv2.polylines(canvas, [points], False, color, 1, cv2.LINE_AA)
        self.provider.set_bytes_data(bytearray(canvas), [canvas.shape[1], canvas.shape[0]])
