"""Independent RGB camera and simulation-time MP4 recording for motion review."""
from datetime import datetime
from pathlib import Path
import json
import os
import subprocess
import sys
import select
import re
import cv2
import numpy as np


def retain_latest_recording(keep):
    """Remove older finalized recordings created here after a new save succeeds."""
    keep=Path(keep)
    current=json.loads(keep.with_suffix('.json').read_text())
    if not keep.is_file() or current.get('frames',0)<1:
        raise ValueError('Latest recording has not been finalized')
    removed=[]
    for video in keep.parent.glob('*.mp4'):
        if video.is_symlink() or not re.fullmatch(r'\d{8}_\d{6}_\d{6}',video.stem) or video.name>=keep.name:continue
        metadata=video.with_suffix('.json')
        if not metadata.is_file() or metadata.is_symlink():continue
        try:info=json.loads(metadata.read_text())
        except (ValueError,OSError):continue
        if info.get('view')!='independent RGB camera; no perception input':continue
        if Path(info.get('video','')).name!=video.name:continue
        video.unlink();metadata.unlink();removed.append(video.name)
    return removed


class MotionRecording:
    def __init__(self, source, stage, root, *, wide_view=False, frame_size=(640, 480), camera_size=(640, 480)):
        from isaacsim.sensors.camera import Camera
        from pxr import UsdGeom
        self.camera=Camera(prim_path='/World/MotionReviewCamera',resolution=camera_size,frequency=30)
        position,orientation=source.get_world_pose(camera_axes='usd')
        self.camera.set_world_pose(position,orientation,camera_axes='usd')
        original=UsdGeom.Camera(stage.GetPrimAtPath(source.prim_path))
        target=UsdGeom.Camera(stage.GetPrimAtPath(self.camera.prim_path))
        for name in ('focalLength','horizontalAperture','verticalAperture','horizontalApertureOffset',
                     'verticalApertureOffset','clippingRange','projection','focusDistance','fStop'):
            value=original.GetPrim().GetAttribute(name).Get()
            if value is not None:
                # The perception crop cuts SO-101 off at the left edge.
                if wide_view and name == 'focalLength':
                    value *= 0.45
                target.GetPrim().GetAttribute(name).Set(value)
        self.camera.initialize()
        self.camera.pause()
        self.root=Path(os.environ.get('FABRIC_RECORDING_DIR',str(Path(root)/'isaac_sim/recordings/fabric_motion')))
        self.writer=None
        self.path=None
        self.frames=0
        self.frame_size = frame_size
        self.camera_shape = (camera_size[1], camera_size[0], 4)
        self.camera_calibration = None

    @classmethod
    def high_resolution_review(cls, source, stage, root, scene, *, view=None):
        size = (2560, 1920)
        recording = cls(source, stage, root, wide_view=True, frame_size=size, camera_size=size)
        camera = recording.camera
        if view is not None:
            eye, target = view
            scene.ViewportManager.set_camera_view(camera.prim_path, eye=eye, target=target)
        position, orientation = camera.get_world_pose(camera_axes='ros')
        world_camera = scene._matrix_from_rt(scene.quaternion_wxyz_to_matrix(orientation), position)
        recording.camera_calibration = dict(
            world_from_camera=world_camera.tolist(), intrinsics=np.asarray(camera.get_intrinsics_matrix()).tolist())
        return recording

    def start(self, now):
        self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.mp4')
        python=os.environ.get('FABRIC_RECORDING_PYTHON','/home/n/miniforge3/envs/lrbo-predator-gpu/bin/python')
        env=os.environ.copy()
        for key in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH','LD_PRELOAD'):
            env.pop(key,None)
        self.writer=subprocess.Popen([python,'-u',str(Path(__file__).resolve()),'--encode',str(self.path),
                                      *map(str,self.frame_size)],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        readable,_,_=select.select([self.writer.stdout],[],[],10)
        if not readable or self.writer.stdout.readline().strip()!=b'READY':
            self.writer.kill();self.writer.wait();self.writer=None
            raise RuntimeError(f'Cannot start MP4 encoder: {self.path}')
        self.started=float(now);self.next_frame=float(now);self.frames=0
        self.camera.resume()
        print(f'MOTION RECORDING START: {self.path}',flush=True)

    def tick(self, now, overlay=None):
        if self.writer is None or float(now)+1e-8<self.next_frame:return
        rgba=self.camera.get_rgba()
        if rgba is None or np.asarray(rgba).shape!=self.camera_shape:return
        if overlay is None:
            frame=cv2.cvtColor(np.asarray(rgba,dtype=np.uint8),cv2.COLOR_RGBA2BGR)
        else:
            rgb = overlay(np.asarray(rgba, dtype=np.uint8)[..., :3], float(now))
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if frame.shape != (self.frame_size[1], self.frame_size[0], 3):
            raise ValueError(f'Unexpected recording frame size: {frame.shape}')
        while self.next_frame<=float(now)+1e-8:
            self.writer.stdin.write(frame.tobytes());self.frames+=1;self.next_frame+=1/30

    def stop(self, now, reason):
        if self.writer is None:return
        encoder=self.writer;self.writer=None
        try:encoder.stdin.close()
        except BrokenPipeError:pass
        try:result=encoder.wait(timeout=15)
        except subprocess.TimeoutExpired:
            encoder.kill();encoder.wait();raise RuntimeError('MP4 encoder did not finish')
        self.camera.pause()
        if result:raise RuntimeError(f'MP4 encoder failed: {self.path}')
        info=dict(video=str(self.path),frames=self.frames,fps=30,simulation_start=self.started,
                  simulation_end=float(now),reason=str(reason),view='independent RGB camera; no perception input',
                  resolution=self.frame_size)
        if self.camera_calibration is not None:
            info['camera_calibration'] = self.camera_calibration
        self.path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
        retain_latest_recording(self.path)
        print(f'MOTION RECORDING SAVED: {self.path} ({self.frames} frames; {reason})',flush=True)


if __name__=='__main__':
    output=Path(sys.argv[2])
    width,height = map(int,sys.argv[3:5]) if len(sys.argv)>3 else (640,480)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),30,(width,height))
    if not writer.isOpened():raise RuntimeError(f'Cannot open MP4: {output}')
    print('READY',flush=True)
    size=width*height*3
    try:
        while True:
            data=sys.stdin.buffer.read(size)
            if not data:break
            if len(data)!=size:raise RuntimeError('Incomplete video frame')
            writer.write(np.frombuffer(data,dtype=np.uint8).reshape(height,width,3))
    finally:writer.release()
    capture=cv2.VideoCapture(str(output));valid,_=capture.read()
    frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));capture.release()
    if not valid or frames<1:raise RuntimeError('Saved MP4 is not playable')
    print(f'MP4 VERIFIED: {frames} frames',flush=True)
