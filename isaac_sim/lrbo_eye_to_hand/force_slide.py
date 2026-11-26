"""Force-gated tabletop approach, adapted from uneven_surface/control.py.

Normal load is positive up; positive controller velocity lifts the tool.
The recording wrist-random-2026-11-25 supplies baseline M=1.2, D=650.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class ForceSlide:
    start: np.ndarray
    end: np.ndarray
    z: float
    table_z: float
    contact_threshold: float=1.
    target_force: float=1.5
    travel_speed: float=.03
    max_z_speed: float=.018
    nominal_contact_z: float | None=None
    mass: float=1.2
    damping: float=650.
    state: str='descend'
    velocity: float=0.
    filtered: float=0.
    distance: float=0.
    closure: float=0.
    time: float=0.
    sustained: float=0.
    lost: float=0.

    def update(self,force,dt):
        if not np.isfinite([force,dt,self.z]).all() or not 0<dt<=.1:
            raise ValueError('Invalid force feedback or control timestep')
        self.time+=dt
        if force>20. or abs(force)>35.:raise ValueError(f'Wrist force limit: {force:.2f} N')
        if self.time>60.:raise ValueError('Force contact/slide timeout')
        self.filtered+=(1-math.exp(-dt/.05))*(force-self.filtered)
        if self.state=='descend':
            self.sustained=self.sustained+dt if self.filtered>self.contact_threshold else 0.
            if self.sustained>=.1:
                self.state='slide';self.velocity=0.
            elif self.filtered<=self.contact_threshold:
                nominal=self.table_z if self.nominal_contact_z is None else self.nominal_contact_z
                speed=self.max_z_speed if self.z>nominal+.003 and self.filtered<.3 else max(0.,(self.target_force-self.filtered)/self.damping)
                self.z-=min(speed,self.max_z_speed)*dt
        elif self.state=='slide':
            decay=math.exp(-self.damping*dt/self.mass)
            self.velocity=float(np.clip(decay*self.velocity+(1-decay)*(self.filtered-self.target_force)/self.damping,-self.max_z_speed,self.max_z_speed))
            if self.filtered<.5:self.velocity=min(self.velocity,-.003)
            self.z+=self.velocity*dt
            contact=self.filtered>.5
            in_band=1.<=self.filtered<=2. and 1.<=force<=2.
            self.lost=0. if contact else self.lost+dt
            if self.lost>5.:raise ValueError('Lost tabletop contact after 5 s downward recovery')
            if in_band:self.distance=min(float(np.linalg.norm(self.end-self.start)),self.distance+self.travel_speed*dt)
            if self.distance>=np.linalg.norm(self.end-self.start)-1e-10:self.state='done'
        if self.z<self.table_z-.025:raise ValueError('Force search exceeded 25 mm command allowance below nominal table')
        fraction=self.distance/max(float(np.linalg.norm(self.end-self.start)),1e-12)
        point=self.start+fraction*(self.end-self.start)
        return np.r_[point[:2],self.z],self.closure


def world_wrist_force(wrench,tool_rotation,wrist_in_tool):
    wrench=np.asarray(wrench,dtype=float).reshape(-1)
    if wrench.shape!=(6,) or not np.isfinite(wrench).all():
        raise ValueError('Invalid wrist force/torque buffer')
    return np.asarray(tool_rotation)@np.asarray(wrist_in_tool)@wrench[:3]
