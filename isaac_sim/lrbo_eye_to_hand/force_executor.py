"""Wrist-force takeover at the prevalidated point above the slide start."""
import json
import os
from pathlib import Path
from datetime import datetime
import numpy as np
from run_paper_slide import PaperExecutor
from force_slide import ForceSlide,world_wrist_force
from reference_gripper import GRIPPER_STIFFNESS,GRIPPER_DAMPING
from paper_slide import support
from continuous_ik import solve_pose
from contact_tracking import measured_gripper_clearance


class ForcePaperExecutor(PaperExecutor):
    def __init__(self,*args,camera=None,detector=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.camera=camera;self.detector=detector;self.force_stage=None;self.original_gripper_gains=None
        self.physics_callback_name=None;self.force_samples=[];self.force_sensor_error=None

    def _camera(self,suspended):
        if self.detector is not None:self.detector.camera_reads_suspended=suspended
        # Suppress camera buffer reads in the host and detector; also stop sensor
        # acquisition when this SDK exposes pause/resume.
        method=getattr(self.camera,'pause' if suspended else 'resume',None)
        if method is not None:method()
        label=getattr(self.detector,'force_status',None)
        if label is not None and not suspended:label.text='Wrist force phase inactive | camera reads enabled'

    def start(self,plan):
        super().start(plan)
        try:
            self.approach_index=max(i for i,p in enumerate(self.phases) if p=='joint approach')
            self.resume_index=max(i for i,p in enumerate(self.phases) if p=='short-side slide')
            metadata=self.robot._articulation_view._metadata
            self.force_row=np.array([metadata.joint_indices['wrist_3_joint']+1],dtype=np.int32)
            self.wrist_in_tool=(np.linalg.inv(self.model.pose('tool0',{}))@self.model.pose('wrist_3_link',{}))[:3,:3]
            from scipy.spatial import ConvexHull,QhullError
            self.force_geometry=[]
            for name,vertices in self.model.collision_vertices():
                unique=np.unique(vertices,axis=0)
                try:unique=unique[ConvexHull(unique).vertices]
                except QhullError:pass
                self.force_geometry.append((name,unique))
            # Convex hulls preserve every directional support extremum and avoid
            # parsing/translating full STL triangle soups at each control tick.
            self.surface=getattr(self.scene,'fabric_surface',None)
            if self.surface is not None:
                self.force_geometry=self.model.collision_vertices()
                print(f'Uneven table physics verified: {self.surface.verify_physics()}',flush=True)
            self.model._contact_pad_vertices=dict(self.force_geometry)
            controller=self.robot.get_articulation_controller()
            kp,kd=controller.get_gains();kp=np.asarray(kp).reshape(-1).copy();kd=np.asarray(kd).reshape(-1).copy()
            self.original_gripper_gains=(kp[self.gripper_indices].copy(),kd[self.gripper_indices].copy())
            kp[self.gripper_indices]=GRIPPER_STIFFNESS;kd[self.gripper_indices]=GRIPPER_DAMPING
            controller.set_gains(kps=kp,kds=kd,save_to_usd=False)
            self.force_stage='approach';self.tare_samples=[];self.stage_time=0.;self.bridge_time=0.
            self.command=self.samples[self.approach_index,:len(self.arm_indices)].copy()
            self._raw_force() # Fail before moving if joint reaction forces are unavailable.
            if os.environ.get('FABRIC_TEST_FORCE_ONLY')=='1':
                if os.environ.get('ISAAC_HEADLESS')!='1' or os.environ.get('FABRIC_TEST_EXECUTE')!='1':
                    raise ValueError('Force-only diagnostic requires explicit headless test execution')
                indices=np.r_[self.arm_indices,self.gripper_indices]
                self.robot.set_joint_positions(self.samples[self.approach_index],joint_indices=indices)
                self.robot.set_joint_velocities(np.zeros(len(indices)),joint_indices=indices)
                self.elapsed=float(self.times[self.approach_index])
                self.point_index=self.approach_index+1;self.point_started=float(self.world.current_time)
                print('TEST ONLY: placed arm at validated pre-start to isolate force control',flush=True)
            folder=Path(__file__).parent/'comparisons'/'executions';folder.mkdir(exist_ok=True,parents=True)
            self.force_log=folder/f'force_slide_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl'
            self.force_samples=[];self.force_sensor_error=None
            self.physics_callback_name=f'fabric_wrist_force_{id(self)}'
            self.world.add_physics_callback(self.physics_callback_name,callback_fn=self._sample_physics_force)
            print(f'Force timing: physics_dt={self.world.get_physics_dt():.8f}; rendering_dt={self.world.get_rendering_dt():.8f}',flush=True)
        except Exception as error:
            self.stop(f'Force initialization failed: {error}')
            raise

    def _sample_physics_force(self,dt):
        if not self.active or self.force_stage not in ('tare','force','bridge'):return
        try:
            raw=self._raw_force()
            if self.force_stage!='tare' and hasattr(self,'tare'):
                force=float((self.tare-raw)[2])
                if force>20. or abs(force)>35.:self.force_sensor_error=f'Instantaneous wrist force limit: {force:.2f} N'
            self.force_samples.append(raw)
            self.force_samples=self.force_samples[-32:]
        except Exception as error:self.force_sensor_error=str(error)

    def _remove_force_callback(self):
        if self.physics_callback_name is not None:
            self.world.remove_physics_callback(self.physics_callback_name)
            self.physics_callback_name=None

    def _raw_force(self):
        wrench=np.asarray(self.robot.get_measured_joint_forces(self.force_row))
        if wrench.shape!=(1,6):raise ValueError(f'Unexpected wrist wrench shape: {wrench.shape}')
        _,rotation=self.solver.compute_forward_kinematics('tool0',self._joints()[self.arm_indices])
        return world_wrist_force(wrench[0],rotation,self.wrist_in_tool)

    def _restore_gripper_gains(self):
        if self.original_gripper_gains is None:return
        controller=self.robot.get_articulation_controller()
        kp,kd=controller.get_gains();kp=np.asarray(kp).reshape(-1).copy();kd=np.asarray(kd).reshape(-1).copy()
        kp[self.gripper_indices],kd[self.gripper_indices]=self.original_gripper_gains
        controller.set_gains(kps=kp,kds=kd,save_to_usd=False)
        self.original_gripper_gains=None

    def stop(self,reason='Stopped'):
        try:super().stop(reason)
        finally:
            self.force_stage=None
            self._remove_force_callback()
            self._restore_gripper_gains()
            self._camera(False)

    def close(self):
        self._remove_force_callback()
        self._camera(False)
        super().close()

    def tick(self):
        if not self.active:return
        if self.force_stage=='approach':
            if self.point_control:
                if self.point_index<=self.approach_index:
                    super().tick()
                    if not self.active or self.point_index<=self.approach_index:return
            else:
                projected=self.elapsed+float(self.world.current_time)-self.last_time
                if projected<self.times[self.approach_index]:
                    super().tick();return
            self.elapsed=float(self.times[self.approach_index]);self.last_time=float(self.world.current_time)
            self._apply(self.samples[self.approach_index],np.r_[self.arm_indices,self.gripper_indices])
            self.force_stage='tare';self.stage_time=0.;self._camera(True)
            self.status('Camera reads paused; holding 20 mm outside corner, settling and taring wrist force')
            return
        if self.force_stage is None or self.force_stage=='fold':
            super().tick()
            if not self.active:
                self._camera(False)
                self._remove_force_callback()
            return
        try:
            now=float(self.world.current_time);dt=now-self.last_time;self.last_time=now
            if dt<0:raise ValueError('Simulation reset during force motion')
            if dt==0:return
            if dt>.1:raise ValueError('Force loop timestep exceeded 100 ms')
            self.stage_time+=dt
            if not np.allclose(self._matrix(self.base_path),self.plan['world_base'],atol=1e-5):raise ValueError('Base moved')
            if not np.allclose(self._matrix('/GreenCube'),self.plan['paper_pose'],atol=1e-5):raise ValueError('Fabric moved; detect again')
            if self.force_sensor_error is not None:raise ValueError(self.force_sensor_error)
            sample_count=len(self.force_samples)
            if sample_count==0:raise ValueError('No fresh physics wrist force samples')
            raw=np.mean(self.force_samples,axis=0);self.force_samples=[]
            if self.force_stage=='tare':
                if self.stage_time>.5:self.tare_samples.append(raw)
                if self.stage_time>=1.:
                    self.tare=np.mean(self.tare_samples,axis=0)
                    _,offset=support(self.model,self.scene.ROBOTIQ_JOINT_MULTIPLIERS,0.,self.plan['rotation'],self.plan['pad'],front_direction=self.plan.get('support_direction'))
                    tcp,_=self.solver.compute_forward_kinematics('tool0',self.command)
                    point=tcp+self.plan['rotation']@offset
                    self.control=ForceSlide(self.plan['contact'][0].copy(),self.plan['corner'].copy(),float(point[2]),float(self.plan['corner'][2]),travel_speed=self.settings.TIP_SPEED_M_S,nominal_contact_z=float(self.plan['contact'][0,2]))
                    self.force_stage='force';self.stage_time=0.;self._force_phase=None
                    self.status('Wrist force tared; descending until force > 1 N for 100 ms')
                return
            force=float((self.tare-raw)[2])
            label=getattr(self.detector,'force_status',None)
            if label is not None:
                label.text=f'Wrist normal: {force:.2f} N | filtered: {self.control.filtered:.2f} N | target: {self.control.target_force:.1f} N | camera paused'
            if force>20. or abs(force)>35.:raise ValueError(f'Wrist force limit: {force:.2f} N')
            if self.force_stage=='bridge':
                self.bridge_time+=dt
                target=self.samples[self.resume_index]
                self._apply(target,np.r_[self.arm_indices,self.gripper_indices])
                actual=self._joints()[np.r_[self.arm_indices,self.gripper_indices]]
                if self.bridge_time>10.:raise ValueError('Corner position command did not converge')
                if self._point_reached(actual,target):
                    self.point_index=self.resume_index+1;self.point_started=now
                    self.elapsed=float(self.times[self.resume_index]);self.force_stage='fold'
                    self._restore_gripper_gains()
                    self.status('Corner reached; resuming original tabletop closure and reference-axis rotation')
                    label=getattr(self.detector,'force_status',None)
                    if label is not None:label.text='Force slide complete | original closure and fold | camera paused'
                return
            point,angle=self.control.update(force,dt)
            if self.control.state!=self._force_phase:
                self._force_phase=self.control.state
                self.status(f'Force stage: {self.control.state}; wrist={force:.2f} N; filtered={self.control.filtered:.2f} N; target={self.control.target_force:.1f} N')
            ratios=self.scene.ROBOTIQ_JOINT_MULTIPLIERS
            _,offset=support(self.model,ratios,angle,self.plan['rotation'],self.plan['pad'],front_direction=self.plan.get('support_direction'))
            tcp=point-self.plan['rotation']@offset
            lower,upper=self.solver.get_cspace_position_limits()
            fk=lambda q:self.solver.compute_forward_kinematics('tool0',q)
            command=solve_pose(fk,tcp,self.plan['rotation'],self.command,lower,upper,max_delta=np.radians(2.))
            target=np.r_[command,angle*np.array(list(ratios.values()))]
            previous=np.r_[self.command,getattr(self,'last_fingers',np.zeros(len(ratios)))]
            self._checked_target(previous,target,self.plan,self.force_geometry,lower,upper,contact_tolerance=.025,compliant_gripper=True)
            actual=self._joints()
            if max(abs(actual[self.arm_indices]-command))>.15:raise ValueError('Force motion arm tracking error')
            clearance=measured_gripper_clearance(self.model,list(self.robot.dof_names),actual,self.plan['world_base'],self.plan['corner'][2],self.surface)
            if clearance<-.001:raise ValueError(f'Measured gripper penetrates table: {clearance*1000:.2f} mm')
            self.command=command;self.last_fingers=target[len(command):]
            self._apply(target,np.r_[self.arm_indices,self.gripper_indices])
            with self.force_log.open('a') as stream:
                stream.write(json.dumps(dict(time_s=now,physics_samples=sample_count,phase=self.control.state,wrist_normal_n=force,filtered_normal_n=self.control.filtered,
                    target_force_n=self.control.target_force,arm_error_rad=float(max(abs(actual[self.arm_indices]-command))),command_contact=point.tolist(),closure_rad=angle,measured_clearance_m=clearance))+'\n')
            if self.control.state=='done':
                # Direct native position command rejoins the original OPEN corner pose.
                # The original executor performs closure and every later waypoint.
                self.bridge_start=actual[np.r_[self.arm_indices,self.gripper_indices]].copy()
                self._checked_target(self.bridge_start,self.samples[self.resume_index],self.plan,
                                     self.force_geometry,lower,upper,contact_tolerance=.001)
                self.force_stage='bridge';self.bridge_time=0.
        except Exception as error:self.stop(f'Force motion stopped: {error}')
