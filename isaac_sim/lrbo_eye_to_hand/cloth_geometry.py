"""Seeded curled corners and local wrinkles for a physical cloth rest shape."""
from dataclasses import dataclass
import numpy as np


@dataclass
class CornerShape:
    half_size: np.ndarray
    heights: np.ndarray
    radii: np.ndarray
    phases: np.ndarray

    @classmethod
    def random(cls,size,seed):
        rng=np.random.default_rng(seed)
        return cls(np.asarray(size[:2])/2,rng.uniform(.018,.024,4),rng.uniform(.045,.065,4),rng.uniform(0,2*np.pi,4))

    @classmethod
    def mostly_flat(cls,size,seed):
        rng=np.random.default_rng(seed)
        return cls(np.asarray(size[:2])/2,rng.uniform(.002,.004,4),rng.uniform(.015,.025,4),rng.uniform(0,2*np.pi,4))

    @property
    def corners(self):return np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*self.half_size

    def height(self,xy):
        xy=np.asarray(xy,dtype=float)
        height=np.zeros(xy.shape[:-1])
        for corner,h,r,phase in zip(self.corners,self.heights,self.radii,self.phases):
            delta=xy-corner;distance=np.linalg.norm(delta,axis=-1)
            envelope=np.exp(-(distance/r)**2)
            wrinkle=.12*h*np.sin(2*np.pi*distance/.025+phase)**2*np.clip(distance/r,0,1)*envelope
            height+=h*envelope+wrinkle
        return height


def cloth_grid(size,spacing=.004):
    nx,ny=np.maximum(2,np.ceil(np.asarray(size[:2])/spacing).astype(int)+1)
    x,y=np.meshgrid(np.linspace(-size[0]/2,size[0]/2,nx),np.linspace(-size[1]/2,size[1]/2,ny),indexing='ij')
    xy=np.c_[x.ravel(),y.ravel()]
    ids=np.arange(len(xy)).reshape(nx,ny)
    a,b,c,d=(v.ravel() for v in (ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]))
    return xy,np.r_[np.c_[a,b,c],np.c_[a,c,d]].astype(np.int32)


def extrude_sheet(vertices,faces,thickness=.0008):
    """Split each triangular prism into three compatible tetrahedra."""
    vertices=np.asarray(vertices,dtype=float);faces=np.asarray(faces,dtype=np.int32)
    count=len(vertices)
    points=np.concatenate([vertices-[0,0,thickness/2],vertices+[0,0,thickness/2]])
    # Sorting every triangle establishes one shared diagonal on each side face.
    a,b,c=np.sort(faces,axis=1).T
    tets=np.concatenate([np.c_[a,b,c,c+count],np.c_[a,b,b+count,c+count],np.c_[a,a+count,b+count,c+count]])
    volume=np.linalg.det(points[tets[:,1:]]-points[tets[:,0,None]])
    negative=volume<0
    tets[negative,:2]=tets[negative,:2][:,::-1]
    return points.astype(np.float32),tets.astype(np.int32)


def tetra_material_points(points,tets):
    """Fixed barycentric material coordinates in a linear FEM mesh."""
    return np.asarray(points)[np.asarray(tets)].mean(axis=1)
