"""Read actual PhysX cloth geometry and validate its resting state."""
import numpy as np


def solid_underside_clearance(surface,points,thickness,faces=None):
    """Check sampled cloth underside against real boards, excluding open gaps."""
    points=np.asarray(points)
    if faces is not None:
        triangles=points[faces]
        points=np.r_[points,triangles.mean(axis=1),
                     (triangles[:,0]+triangles[:,1])/2,
                     (triangles[:,1]+triangles[:,2])/2,
                     (triangles[:,2]+triangles[:,0])/2]
    height=surface.height_xy(points[:,:2],bridge_gap=False)
    valid=np.isfinite(height)
    return float(np.min(points[valid,2]-thickness/2-height[valid])) if valid.any() else float('inf')


class SettlingWindow:
    """Distinguish bounded contact jitter from ongoing drape or translation."""
    def __init__(self):self.history=[]
    def update(self,now,points,corner_ids):
        if self.history and now<=self.history[-1][0]:self.history=[]
        self.history.append((float(now),points.copy()))
        while len(self.history)>1 and self.history[1][0]<=now-.5:self.history.pop(0)
        excursion=np.ptp(np.asarray([sample[1] for sample in self.history]),axis=0)
        rms=float(np.sqrt(np.mean(excursion**2)))
        corner=float(np.linalg.norm(excursion[corner_ids],axis=1).max())
        ready=self.history[-1][0]-self.history[0][0]>=.5-1e-6 and rms<.001 and corner<.002
        return ready,rms,corner


class ClothReadback:
    def poll(self,now):
        from omni.physx import get_physx_interface
        from pxr import UsdGeom,Usd
        # PhysX's CPU tensor view cannot read deformable nodes in this SDK.
        # Explicit USD readback keeps the rigid-body/wrist tensor API unchanged.
        get_physx_interface().update_transformations(False,True)
        mesh=UsdGeom.PointBased.Get(self.stage,'/GreenCube/SimMesh')
        local=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        matrix=np.asarray(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),dtype=float).T
        points=local@matrix[:3,:3].T+matrix[:3,3]
        self.full_points=points.copy()
        if getattr(self,'skin',None) is not None:
            # Render the measured FEM surface; this never drives the simulation.
            from pxr import Vt
            root=UsdGeom.Xformable(self.stage.GetPrimAtPath('/GreenCube'))
            inverse=np.linalg.inv(np.asarray(root.ComputeLocalToWorldTransform(Usd.TimeCode.Default()),dtype=float).T)
            skin_points=(points@inverse[:3,:3].T+inverse[:3,3]).astype(np.float32)
            self.skin.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(skin_points))
        if getattr(self,'node_pair_count',None) is not None:
            count=self.node_pair_count
            points=(points[:count]+points[count:])/2
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise RuntimeError('Invalid cloth nodal positions')
        if np.linalg.norm(points.mean(0)[:2]-self.center[:2])>.2:raise RuntimeError('Physical cloth moved outside the grasp workspace')
        support=self.surface.height_xy(points[:,:2],bridge_gap=False)
        supported=np.isfinite(support)
        thin_surface=getattr(self,'node_pair_count',None) is None
        min_clearance=solid_underside_clearance(self.surface,points,self.thickness,self.faces if thin_surface else None)
        if min_clearance<(-.0002 if thin_surface else -.003):
            raise RuntimeError(f'Cloth underside penetrated solid tabletop by {-min_clearance*1000:.3f} mm')
        if self.corner_ids is None:
            self.corner_ids=np.linalg.norm(points[:,None,:2]-self.initial_corners_xy[None],axis=2).argmin(0)
        if self.previous_time is not None and now>self.previous_time:
            # Contact solver jitter should not indefinitely block perception.
            # Require a whole 0.5 s window with small positional excursions;
            # slow continuous drift is still rejected across that window.
            if not hasattr(self,'settling_window'):self.settling_window=SettlingWindow()
            self.ready,self.settling_rms,self.settling_corner=self.settling_window.update(now,points,self.corner_ids)
            # A stable mesh underneath the table is a failed collision setup,
            # never a valid observation for planning or executing a grasp.
            if min_clearance<(-.00005 if thin_surface else -.001):
                self.ready=False
        self.points=points.copy();self.previous=points.copy();self.previous_time=now
        if not self._reported and now-getattr(self,'last_diag',-10.)>2.:
            self.last_diag=now
            print(f'Cloth settling: t={now:.2f}; corner gaps mm={self.corner_gaps_mm().round(2).tolist()}; stable={self.ready}; window RMS={getattr(self,"settling_rms",float("nan"))*1000:.3f} mm; corner excursion={getattr(self,"settling_corner",float("nan"))*1000:.3f} mm; min gap={np.min(points[supported,2]-support[supported])*1000 if supported.any() else float("nan"):.3f} mm',flush=True)
        if self.ready and not self._reported:
            print(f'Physical cloth settled: corner gaps mm={self.corner_gaps_mm().round(2).tolist()}; world center={self.points.mean(0).round(4).tolist()}',flush=True);self._reported=True
        return self.ready

    def reset(self):
        """Recreate only the deformable actor from its original authored state.

        This CPU-readback scene cannot write GPU deformable node tensors.
        Deactivating/re-enabling the prim resets native contact and velocity
        state without resetting the world or robot articulation.
        """
        from pxr import Gf,UsdGeom,Vt
        from omni.physx.scripts import physicsUtils
        root=self.stage.GetPrimAtPath('/GreenCube')
        root.SetActive(False)
        try:
            self.world.step(render=False)  # Flush removal of the old PhysX actor.
        finally:root.SetActive(True)
        physicsUtils.set_or_add_translate_op(UsdGeom.Xform(root),Gf.Vec3d(*map(float,self.center)))
        rotation=Gf.Matrix3d(*map(float,self.rotation.T.ravel()))
        physicsUtils.set_or_add_orient_op(UsdGeom.Xform(root),Gf.Quatf(rotation.ExtractRotation().GetQuat()))
        mesh=UsdGeom.PointBased.Get(self.stage,'/GreenCube/SimMesh')
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(self._initial_sim_points.astype(np.float32)))
        mesh.CreateVelocitiesAttr(Vt.Vec3fArray.FromNumpy(np.zeros_like(self._initial_sim_points,dtype=np.float32)))
        self.points=None;self.corner_ids=None;self.previous=None;self.previous_time=None
        self.stable_since=None;self.ready=False;self.last_error=None;self._reported=False
        self.last_diag=-10.
        for name in ('settling_window','settling_rms','settling_corner'):
            if hasattr(self,name):delattr(self,name)
        self.world.step(render=False)  # Recreate and advance the restored actor.
        self.poll(float(self.world.current_time))
        print('CLOTH RESET: initial shape restored; nodal velocities reset; waiting to settle',flush=True)

    def corner_gaps_mm(self):
        corners=self.points[self.corner_ids]
        return (corners[:,2]-self.surface.height_xy(corners[:,:2],bridge_gap=True))*1000

    def snapshot(self):
        if self.points is None:raise RuntimeError('Cloth physics is not initialized')
        return self.points.copy()
