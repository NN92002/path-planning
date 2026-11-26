"""Position-goal convergence without a software speed/acceleration profile."""
import numpy as np


def point_reached(actual,target,arm_count,main_gripper_index,fk):
    actual=np.asarray(actual,dtype=float);target=np.asarray(target,dtype=float)
    if actual.shape!=target.shape or not np.isfinite(actual).all() or not np.isfinite(target).all():
        raise ValueError('Invalid point-control joint state')
    if max(abs(actual[:arm_count]-target[:arm_count]))>.02:return False
    if abs(actual[arm_count+main_gripper_index]-target[arm_count+main_gripper_index])>.004:return False
    p,r=fk(actual[:arm_count]);desired_p,desired_r=fk(target[:arm_count])
    angle=np.arccos(np.clip((np.trace(desired_r.T@r)-1)/2,-1.,1.))
    return bool(np.linalg.norm(p-desired_p)<=.0007 and angle<=.01)
