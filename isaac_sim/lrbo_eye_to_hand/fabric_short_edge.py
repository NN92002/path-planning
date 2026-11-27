"""Select cloth short sides from four measured corner coordinates."""
import numpy as np
from paper_slide import pixels_on_table


def short_edge_targets(geometry,intrinsics,world_camera,height,robot_xy,projector=None,edge_projector=None):
    """Order four corners, compare opposite side pairs, retain short sides only."""
    corners=np.asarray(geometry.get('corner',[]),dtype=float).reshape(-1,2)
    if len(corners)!=4:raise ValueError(f'Need exactly 4 detected corners to measure short/long sides; got {len(corners)}')
    if not np.isfinite(corners).all():raise ValueError('Nonfinite predicted corner coordinates')
    project=edge_projector or projector or (lambda p:pixels_on_table(p,intrinsics,world_camera,height))
    world=np.asarray(project(corners),dtype=float)
    if world.shape!=(4,3) or not np.isfinite(world).all():raise ValueError('Four corners require valid measured depth')
    centre=world.mean(axis=0)
    order=np.argsort(np.arctan2(world[:,1]-centre[1],world[:,0]-centre[0]))
    world=world[order];corners=corners[order]
    edges=np.roll(world,-1,axis=0)-world
    turns=np.cross(edges[:,:2],np.roll(edges[:,:2],-1,axis=0))
    lengths=np.linalg.norm(edges,axis=1)
    if np.any(turns<=1e-8) or np.any(lengths<.02):raise ValueError('Four corners do not form a valid convex cloth quadrilateral')
    pairs=np.array([(lengths[0]+lengths[2])/2,(lengths[1]+lengths[3])/2])
    if pairs.max()<pairs.min()*1.1:raise ValueError('Four-corner geometry does not distinguish short and long sides')
    short_pair=int(np.argmin(pairs));indices=[short_pair,short_pair+2]
    pixel_centre=corners.mean(axis=0);candidates=[]
    for edge_index in indices:
        other=(edge_index+1)%4
        edge_pixels=corners[[edge_index,other]];world_edge=world[[edge_index,other]]
        tangent=edge_pixels[1]-edge_pixels[0];tangent/=np.linalg.norm(tangent)
        normal=np.array([-tangent[1],tangent[0]])
        if normal@(pixel_centre-edge_pixels.mean(axis=0))<0:normal*=-1
        for endpoint,direction in [(0,tangent),(1,-tangent)]:
            corner=edge_pixels[endpoint]
            candidates.append(dict(pixels=np.array([corner,corner+15*direction,corner+15*normal]),
                length_m=float(lengths[edge_index]),score=float(np.linalg.norm(world_edge[endpoint,:2]-robot_xy)),
                world_edge=world_edge.copy(),world_polyline=world_edge.copy(),target_source='predicted_corner',
                edge_index=edge_index,length_rank=0,edge_method='four_corners',
                observed_edge_lengths_m=lengths.tolist(),opposite_pair_lengths_m=pairs.tolist()))
    return sorted(candidates,key=lambda item:(item['score'],item['length_m']))


def inward_offset_segment(edge, inward, distance=.03):
    edge=np.asarray(edge,dtype=float)
    inward=np.asarray(inward,dtype=float).copy()
    if edge.shape!=(2,3) or not np.isfinite(edge).all() or not np.isfinite(inward).all():
        raise ValueError('Expected finite 3D edge endpoints and inward direction')
    tangent=edge[1]-edge[0];tangent[2]=0.
    if np.linalg.norm(tangent)<1e-8:raise ValueError('Degenerate edge')
    tangent/=np.linalg.norm(tangent)
    normal=np.cross([0.,0.,1.],tangent)
    if normal@inward<0:normal*=-1
    if distance<=0:raise ValueError('Offset must be positive')
    return edge+float(distance)*normal


def corner_tool_z_twist(edge,target,inward,angle_deg=3.):
    """Mirror tool roll at opposite edge ends, viewed from outside looking in."""
    edge=np.asarray(edge,dtype=float);target=np.asarray(target,dtype=float)
    inward=np.asarray(inward,dtype=float)
    if edge.shape!=(2,3) or target.shape!=(3,) or inward.shape!=(3,) or not all(np.isfinite(x).all() for x in (edge,target,inward)):
        raise ValueError('Expected finite edge, target and inward direction')
    if not np.isfinite(angle_deg) or angle_deg<0:raise ValueError('Twist magnitude must be finite and nonnegative')
    right=np.cross(inward,[0.,0.,1.])
    norm=np.linalg.norm(right)
    if norm<1e-8:raise ValueError('Inward direction must have a tabletop component')
    right/=norm
    if abs((edge[1]-edge[0])@right)<1e-8:raise ValueError('Edge does not define left/right endpoints')
    side=float((target-edge.mean(axis=0))@right)
    if abs(side)<1e-8:raise ValueError('Target is at edge midpoint; corner twist direction is ambiguous')
    return float(angle_deg if side<0 else -angle_deg)


def offset_grasp_target(edge,corner,inward,inward_m=.003,along_m=.003):
    """Offset a corner inward and along its edge toward the opposite endpoint."""
    edge=np.asarray(edge,dtype=float);corner=np.asarray(corner,dtype=float)
    inward=np.asarray(inward,dtype=float).copy()
    if edge.shape!=(2,3) or corner.shape!=(3,) or inward.shape!=(3,) or not all(np.isfinite(x).all() for x in (edge,corner,inward)):
        raise ValueError('Expected finite edge, corner and inward direction')
    if not np.isfinite([inward_m,along_m]).all() or min(inward_m,along_m)<0:
        raise ValueError('Grasp offsets must be finite and nonnegative')
    along=edge[1]-edge[0];along[2]=0.;inward[2]=0.
    if min(np.linalg.norm(along),np.linalg.norm(inward))<1e-8:raise ValueError('Degenerate grasp offset directions')
    along/=np.linalg.norm(along);inward/=np.linalg.norm(inward)
    if np.linalg.norm(corner[:2]-edge[1,:2])<np.linalg.norm(corner[:2]-edge[0,:2]):along*=-1
    return corner+float(inward_m)*inward+float(along_m)*along,along
