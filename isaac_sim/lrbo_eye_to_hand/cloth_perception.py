"""Measured boundary depth projection and lower-pad insertion checks."""
import numpy as np


def pixels_on_cloth(pixels,depth,intrinsics,world_camera,surface,radius=5,minimum_gap=-.002):
    depth=np.asarray(depth,dtype=float);height,width=depth.shape
    inverse=np.linalg.inv(intrinsics);result=[]
    for pixel in np.asarray(pixels,dtype=float).reshape(-1,2):
        u,v=np.rint(pixel).astype(int)
        xx,yy=np.meshgrid(np.arange(max(0,u-radius),min(width,u+radius+1)),np.arange(max(0,v-radius),min(height,v+radius+1)))
        uv=np.c_[xx.ravel(),yy.ravel()];d=depth[uv[:,1],uv[:,0]]
        rays=np.c_[uv,np.ones(len(uv))]@inverse.T
        points=(rays*d[:,None])@world_camera[:3,:3].T+world_camera[:3,3]
        gap=points[:,2]-surface.height_xy(points[:,:2],bridge_gap=True)
        valid=np.isfinite(d)&(d>0)&np.isfinite(gap)&(gap>minimum_gap)
        if not np.any(valid):raise ValueError('No valid surface depth near cloth target; detect again')
        candidates=np.flatnonzero(valid)
        chosen=candidates[np.linalg.norm(uv[candidates]-pixel,axis=1).argmin()]
        result.append(points[chosen])
    return np.array(result)


class ClothHeightField:
    def __init__(self,points,thickness=.0008):
        from scipy.interpolate import LinearNDInterpolator
        points=np.asarray(points,dtype=float)
        self.interpolate=LinearNDInterpolator(points[:,:2],points[:,2],fill_value=np.nan)
        self.half_thickness=float(thickness)/2

    def lower_pad_clearance(self,model,ratios,plan):
        from edge_tip_path import transform_points
        values={name:0. for name in ratios}
        vertices=dict(model.collision_vertices())[plan['pad']]
        local=transform_points(np.linalg.inv(model.pose('tool0',values))@model.pose(plan['pad'],values),vertices)
        points=local@plan['rotation'].T+plan['tcp'][-1]
        cloth_z=self.interpolate(points[:,:2])-self.half_thickness
        valid=np.isfinite(cloth_z)
        if not np.any(valid):return -float('inf')
        return float(np.min(cloth_z[valid]-points[valid,2]))
