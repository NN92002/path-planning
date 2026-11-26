"""Observe physical cloth pinch and lift without creating attachments."""
import numpy as np


class ClothGraspMonitor:
    def __init__(self,model,pad_names,initial_points=None):
        from scipy.spatial import ConvexHull
        vertices=dict(model.collision_vertices())
        self.hulls={name:ConvexHull(np.unique(vertices[name],axis=0)).equations for name in pad_names}
        self.bounds={name:(vertices[name].min(0)-.0012,vertices[name].max(0)+.0012) for name in pad_names}
        self.ids=None;self.baseline=None;self.initial_local=None;self.verified=False
        self.initial_points=None if initial_points is None else np.asarray(initial_points,dtype=float).copy()
        self.lift_observed=False

    def update(self,points,pad_world,tool_world,closed,capture=True):
        points=np.asarray(points,dtype=float)
        if self.initial_points is None:self.initial_points=points.copy()
        self.verified=False
        if not closed and self.ids is None:return False
        distance=[]
        for name,equations in self.hulls.items():
            inverse=np.linalg.inv(pad_world[name])
            local=points@inverse[:3,:3].T+inverse[:3,3]
            lower,upper=self.bounds[name]
            candidates=np.all((local>=lower)&(local<=upper),axis=1)
            signed=np.full(len(points),np.inf)
            if np.any(candidates):
                signed[candidates]=np.max(local[candidates]@equations[:,:3].T+equations[:,3],axis=1)
            distance.append(signed)
        # The same cloth material must lie against both pad collision hulls.
        near=np.all((np.asarray(distance)>=-.001)&(np.asarray(distance)<=.0012),axis=0)
        inverse=np.linalg.inv(tool_world)
        local=points@inverse[:3,:3].T+inverse[:3,3]
        if capture and closed:
            ids=np.flatnonzero(near)
            if len(ids)>=2:
                first=self.ids is None
                self.ids=ids;self.baseline=self.initial_points[ids].copy();self.initial_local=local[ids].copy()
                if first:print(f'Physical cloth pinch observed: {len(ids)} material points between both pads',flush=True)
            else:
                self.ids=None;self.baseline=None;self.initial_local=None
        elif closed and self.ids is not None:
            # Contact can roll across the same cloth while it remains clamped.
            # New material coordinates still use their pre-grasp heights.
            added=np.setdiff1d(np.flatnonzero(near),self.ids)
            if len(added):
                self.ids=np.r_[self.ids,added]
                self.baseline=np.r_[self.baseline,self.initial_points[added]]
                self.initial_local=np.r_[self.initial_local,local[added]]
        self.metrics=dict(between_pads=int(np.count_nonzero(near)),captured=0 if self.ids is None else len(self.ids))
        if self.ids is not None:
            displacement=np.linalg.norm(local[self.ids]-self.initial_local,axis=1)
            lift=points[self.ids,2]-self.baseline[:,2]
            # Material may roll along the pad while still being physically
            # pinched. Retention is defined by both pad surfaces, not an
            # arbitrary limit on travel inside the jaw.
            if np.count_nonzero((lift>=.003)&near[self.ids])>=2:self.lift_observed=True
            # Folding can bring the held cloth back below its initial curled
            # height. Require an observed lift and a current physical pinch.
            self.verified=bool(self.lift_observed and closed and np.count_nonzero(near)>=2)
            self.metrics.update(max_lift_mm=float(lift.max()*1000),min_slip_mm=float(displacement.min()*1000),
                                retained=int(np.count_nonzero(near[self.ids])),verified=self.verified)
        import os
        trace=os.environ.get('FABRIC_TEST_CLOTH_TRACE')
        if trace and closed:
            np.savez(trace+'.npz',cloth_points=points,tool_world=tool_world,
                     pad_world=np.array(list(pad_world.values())),pad_names=np.array(list(pad_world)),
                     captured_ids=np.array([] if self.ids is None else self.ids,dtype=int),
                     baseline=np.array([] if self.baseline is None else self.baseline))
        return bool(closed and np.count_nonzero(near)>=2)
