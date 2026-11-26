"""Measure observed cloth boundary curves; corner count does not gate planning."""
import cv2
import numpy as np
from paper_slide import pixels_on_table


def boundary_edges(geometry):
    """Split real boundary turns and join nearby collinear skeleton fragments."""
    pieces=[]
    for raw in geometry.get('outer edge',[]):
        points=np.asarray(raw,dtype=float).reshape(-1,2)
        if len(points)<2:continue
        if not np.isfinite(points).all():raise ValueError('Nonfinite outer edge coordinates')
        closed=len(points)>3 and np.linalg.norm(points[0]-points[-1])<6.
        points=cv2.approxPolyDP(points.astype(np.float32)[:,None],1.5,closed).reshape(-1,2).astype(float)
        # Rounded cloth corners can spread one turn over several nearby
        # vertices. Group those turns, including across a closed contour seam.
        turns=[]
        for i in range(len(points)):
            if not closed and i in (0,len(points)-1):continue
            va=points[i]-points[(i-1)%len(points)];vb=points[(i+1)%len(points)]-points[i]
            scale=np.linalg.norm(va)*np.linalg.norm(vb)
            if scale<1e-8:continue
            angle=float(np.degrees(np.arccos(np.clip(va@vb/scale,-1.,1.))))
            if angle>=25.:turns.append((i,angle))
        groups=[]
        for turn in turns:
            if groups and np.linalg.norm(points[turn[0]]-points[groups[-1][-1][0]])<=12.:
                groups[-1].append(turn)
            else:groups.append([turn])
        if closed and len(groups)>1 and np.linalg.norm(points[groups[0][0][0]]-points[groups[-1][-1][0]])<=12.:
            groups[0]=groups.pop()+groups[0]
        cuts=sorted(max(group,key=lambda item:item[1])[0] for group in groups if sum(v for _,v in group)>=55.)
        if closed:
            if len(cuts)<2:continue
            segments=[]
            for i,start in enumerate(cuts):
                end=cuts[(i+1)%len(cuts)]
                segments.append(points[start:end+1] if end>start else np.r_[points[start:],points[:end+1]])
        else:
            cuts=sorted(set([0,*cuts,len(points)-1]))
            segments=[points[a:b+1] for a,b in zip(cuts[:-1],cuts[1:])]
        for edge in segments:
            if len(edge)>1 and np.linalg.norm(np.diff(edge,axis=0),axis=1).sum()>=4.:pieces.append(edge)
    while True:
        best=None
        for i in range(len(pieces)):
            for j in range(i+1,len(pieces)):
                for reverse_a in [False,True]:
                    for reverse_b in [False,True]:
                        a=pieces[i][::-1] if reverse_a else pieces[i]
                        b=pieces[j][::-1] if reverse_b else pieces[j]
                        va=a[-1]-a[0];vb=b[-1]-b[0]
                        scale=np.linalg.norm(va)*np.linalg.norm(vb)
                        gap=np.linalg.norm(a[-1]-b[0])
                        if scale<1e-8 or gap>8. or va@vb/scale<np.cos(np.radians(20.)):continue
                        if best is None or gap<best[0]:best=(gap,i,j,np.r_[a,b])
        if best is None:break
        _,i,j,joined=best;pieces[i]=joined;pieces.pop(j)
    return [p for p in pieces if np.linalg.norm(np.diff(p,axis=0),axis=1).sum()>=20. and np.linalg.norm(p[-1]-p[0])>=10.]


def fit_boundary_line(world):
    """Fit a metric tabletop line to arc-length sampled boundary points."""
    world=np.asarray(world,dtype=float)
    lengths=np.linalg.norm(np.diff(world[:,:2],axis=0),axis=1)
    distance=np.r_[0.,np.cumsum(lengths)]
    keep=np.r_[True,np.diff(distance)>1e-9]
    if distance[-1]<1e-8:raise ValueError('Degenerate boundary line')
    samples=np.linspace(0.,distance[-1],min(512,max(16,int(np.ceil(distance[-1]/.002))+1)))
    xy=np.column_stack([np.interp(samples,distance[keep],world[keep,j]) for j in range(2)])
    selected=np.ones(len(xy),dtype=bool)
    for _ in range(4):
        centre=xy[selected].mean(axis=0)
        _,_,axes=np.linalg.svd(xy[selected]-centre,full_matrices=False)
        tangent=axes[0]
        normal=np.array([-tangent[1],tangent[0]])
        error=abs((xy-centre)@normal)
        median=np.median(error);mad=np.median(abs(error-median))
        updated=error<=max(.0015,median+2.5*mad)
        if updated.sum()<2 or np.array_equal(updated,selected):break
        selected=updated
    along=(world[:,:2]-centre)@tangent
    edge_xy=centre+np.array([along.min(),along.max()])[:,None]*tangent
    if (edge_xy[1]-edge_xy[0])@(world[-1,:2]-world[0,:2])<0:edge_xy=edge_xy[::-1]
    return np.c_[edge_xy,np.full(2,np.median(world[:,2]))],float(np.sqrt(np.mean(error**2)))


def short_edge_targets(geometry,intrinsics,world_camera,height,robot_xy,projector=None,edge_projector=None):
    corners=np.asarray(geometry.get('corner',[]),dtype=float).reshape(-1,2)
    if not np.isfinite(corners).all():raise ValueError('Nonfinite predicted corner coordinates')
    lines=boundary_edges(geometry)
    if not lines:raise ValueError('No usable predicted outer boundary')
    cloud=np.unique(np.concatenate(lines),axis=0)
    centre=cloud.mean(0)
    if np.linalg.matrix_rank(cloud-centre,tol=1.)<2:
        inner=[np.asarray(p,dtype=float).reshape(-1,2) for p in geometry.get('inner edge',[]) if len(p)]
        if not inner:raise ValueError('Boundary alone does not establish which side is inside the cloth')
        interior=np.concatenate(inner)
        if not np.isfinite(interior).all():raise ValueError('Nonfinite inner edge coordinates')
        centre=interior.mean(0)
    project=edge_projector or projector or (lambda p:pixels_on_table(p,intrinsics,world_camera,height))
    candidates=[]
    for edge_index,line in enumerate(lines):
        try:
            world=np.asarray(project(line),dtype=float)
            if world.shape!=(len(line),3) or not np.isfinite(world).all():continue
            length=float(np.linalg.norm(np.diff(world,axis=0),axis=1).sum())
            if length<.02:continue
            fitted,fit_rms=fit_boundary_line(world)
            tangent=line[-1]-line[0];tangent/=np.linalg.norm(tangent)
            normal=np.array([-tangent[1],tangent[0]])
            separation=float(normal@(centre-line.mean(0)))
            if abs(separation)<1.:continue
            if separation<0:normal*=-1
            supported=[c for c in corners if np.linalg.norm(line-c,axis=1).min()<=12.]
            targets=[(c,'predicted_corner') for c in supported] or [(line[0],'edge_endpoint'),(line[-1],'edge_endpoint')]
            seen=[]
            for corner,source in targets:
                if any(np.linalg.norm(corner-c)<3. for c in seen):continue
                seen.append(corner)
                direction=tangent if np.linalg.norm(corner-line[0])<=np.linalg.norm(corner-line[-1]) else -tangent
                pixels=np.array([corner,corner+15*direction,corner+15*normal])
                nearest=int(np.linalg.norm(line-corner,axis=1).argmin())
                score=float(np.linalg.norm(world[nearest,:2]-robot_xy))
                candidates.append(dict(pixels=pixels,length_m=length,score=score,world_edge=fitted.copy(),edge_fit_rms_m=fit_rms,
                                       world_polyline=world.copy(),target_source=source,edge_index=edge_index))
        except ValueError:
            continue
    if not candidates:raise ValueError('No observed boundary with valid length and interior direction')
    # Only the shortest observed length band is eligible for grasping.
    # An IK failure must not silently change the requested side to a long edge.
    upper=-1.;rank=-1
    for candidate in sorted(candidates,key=lambda item:item['length_m']):
        if candidate['length_m']>upper+1e-9:
            rank+=1;upper=candidate['length_m']*1.25
        candidate['length_rank']=rank
    lengths=sorted(set(c['length_m'] for c in candidates))
    shortest=[c for c in candidates if c['length_rank']==0]
    for candidate in shortest:candidate['observed_edge_lengths_m']=lengths
    return sorted(shortest,key=lambda item:(item['score'],item['length_m']))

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
