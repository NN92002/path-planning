"""Sample new cloth placement within the same camera/table working region."""
import numpy as np


def sample_cloth_pose(center,table_size,size,rng,previous_center=None,previous_yaw=None):
    center=np.asarray(center,dtype=float)[:2]
    for _ in range(256):
        yaw=float(rng.uniform(-np.pi,np.pi))
        rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        extent=np.abs(rotation)@(np.asarray(size[:2])/2)
        available=np.minimum(np.asarray(table_size)/2-extent-.04,[.08,.04])
        if np.any(available<=0):continue
        xy=center+rng.uniform(-available,available)
        if previous_center is not None and np.linalg.norm(xy-np.asarray(previous_center)[:2])<.02:continue
        if previous_yaw is not None:
            angle=abs((yaw-previous_yaw+np.pi/2)%np.pi-np.pi/2)
            if angle<np.radians(10.):continue
        return xy,yaw
    raise ValueError('Could not sample a different cloth pose within the workspace')


def regenerate_cloth(world,stage,cloth,center,table_size,rng=None,*,pose=None):
    """Replace just the cloth actor with a new undeformed one."""
    rng=np.random.default_rng() if rng is None else rng
    size=np.asarray(cloth.shape.half_size)*2
    old_yaw=float(np.arctan2(cloth.rotation[1,0],cloth.rotation[0,0]))
    xy,yaw = pose if pose is not None else sample_cloth_pose(center,table_size,size,rng,cloth.center,old_yaw)
    seed=int(rng.integers(0,2**32,dtype=np.uint32))
    root=stage.GetPrimAtPath('/GreenCube')
    root.SetActive(False)
    world.step(render=False)  # Remove the old native deformable before replacing it.
    stage.RemovePrim('/GreenCube')
    replacement=type(cloth)(world,stage,xy,yaw,size,cloth.surface,seed)
    world.step(render=False)
    replacement.poll(float(world.current_time))
    print(f'CLOTH REGENERATED: center={xy.tolist()}; yaw={np.degrees(yaw):.1f}; seed={seed}',flush=True)
    return replacement
