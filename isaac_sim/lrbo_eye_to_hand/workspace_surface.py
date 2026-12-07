"""Map the reference bending-gap table into this workspace's world frame."""
import numpy as np
import os
from dataclasses import replace
from uneven_surface_model import generate,SEAM,Y_BOUNDS


class WorkspaceSurface:
    def __init__(self,seed,center=(.45,0.),nominal_z=.03,mode='bending-gap',seam_scale=None):
        source=generate(mode,int(seed),18000.,120.)
        self.seam_scale=float(os.environ.get('FABRIC_TABLE_SEAM_SCALE','.1') if seam_scale is None else seam_scale)
        if not np.isfinite(self.seam_scale) or not 0<=self.seam_scale<=1:
            raise ValueError('Table seam scale must be between 0 and 1')
        gap=source.gap*self.seam_scale
        boards=tuple(replace(board,x_bounds=(board.x_bounds[0],SEAM-gap/2) if i==0 else (SEAM+gap/2,board.x_bounds[1]),
                             step=board.step*self.seam_scale) for i,board in enumerate(source.boards))
        self.source=replace(source,gap=gap,step=source.step*self.seam_scale,boards=boards)
        self.center=np.asarray(center,dtype=float)[:2]
        self.nominal_z=float(nominal_z)
        self.paths=['/Worksurface/Left','/Worksurface/Right']

    def reference_xy(self,xy):
        xy=np.asarray(xy,dtype=float)
        return xy[...,1]-self.center[1]+.5,-(xy[...,0]-self.center[0])

    def height_xy(self,xy,bridge_gap=False):
        x,y=self.reference_xy(xy)
        height=np.full(np.shape(x),np.nan,dtype=float)
        for board in self.source.boards:
            mask=(x>=board.x_bounds[0])&(x<=board.x_bounds[1])&(y>=Y_BOUNDS[0])&(y<=Y_BOUNDS[1])
            height=np.where(mask,self.nominal_z+board.height(x,y),height)
        if bridge_gap and self.source.gap>0:
            left,right=self.source.boards
            lo,hi=left.x_bounds[1],right.x_bounds[0]
            mask=(x>lo)&(x<hi)&(y>=Y_BOUNDS[0])&(y<=Y_BOUNDS[1])
            f=np.clip((x-lo)/(hi-lo),0,1)
            z=(1-f)*left.height(lo,y)+f*right.height(hi,y)
            height=np.where(mask,self.nominal_z+z,height)
        return height

    @property
    def upper_height(self):
        """Conservative solid tabletop maximum for collision broad-phase checks."""
        return self.nominal_z+max(board.step+abs(board.ramp)*max(abs(board.x_bounds[0]-SEAM),abs(board.x_bounds[1]-SEAM))
                                  +sum(abs(wave.amplitude) for wave in board.waves) for board in self.source.boards)

    def clearance(self,points):
        points=np.asarray(points,dtype=float)
        difference=points[:,2]-self.height_xy(points[:,:2])
        return float(np.nanmin(difference)) if np.isfinite(difference).any() else float('inf')

    def world_meshes(self):
        result=[]
        for board in self.source.boards:
            vertices,triangles=board.mesh()
            world=np.column_stack((self.center[0]-vertices[:,1],self.center[1]-.5+vertices[:,0],self.nominal_z+vertices[:,2]))
            result.append((world.astype('<f4'),triangles))
        return result

    def install(self,stage):
        from pxr import Gf,PhysxSchema,UsdGeom,UsdPhysics,UsdShade,Vt
        UsdGeom.Xform.Define(stage,'/Worksurface')
        meshes=self.world_meshes()
        for path,board,(vertices,triangles),color in zip(self.paths,self.source.boards,meshes,[(.61,.345,.15)]*2):
            mesh=UsdGeom.Mesh.Define(stage,path)
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles),3,dtype=np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel()))
            mesh.CreateExtentAttr([Gf.Vec3f(*map(float,vertices.min(0))),Gf.Vec3f(*map(float,vertices.max(0)))])
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            prim=mesh.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            import os
            approximation='sdf' if os.environ.get('FABRIC_DEFORMABLE','1')!='0' else 'none'
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
            if approximation=='sdf':
                PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(1024)
            collider=PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collider.CreateContactOffsetAttr(.001);collider.CreateRestOffsetAttr(0.)
            material=UsdShade.Material.Define(stage,path+'Material')
            physics=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            physics.CreateStaticFrictionAttr(board.friction);physics.CreateDynamicFrictionAttr(board.friction)
            physics.CreateRestitutionAttr(0.)
            compliant=PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
            compliant.CreateFrictionCombineModeAttr('max')
            compliant.CreateCompliantContactStiffnessAttr(self.source.stiffness)
            compliant.CreateCompliantContactDampingAttr(self.source.damping)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
        return self.source.metadata([b.mesh() for b in self.source.boards]) | dict(world_center=self.center.tolist(),world_nominal_z_m=self.nominal_z,seam_scale=self.seam_scale)

    def verify_physics(self):
        from omni.physx import get_physx_scene_query_interface
        query=get_physx_scene_query_interface();errors=[]
        for path,board in zip(self.paths,self.source.boards):
            for x in np.linspace(max(.12,board.x_bounds[0]+.0002),board.x_bounds[1]-.0002,9):
                for y in np.linspace(Y_BOUNDS[0]+.02,Y_BOUNDS[1]-.02,5):
                    wx,wy=self.center[0]-y,self.center[1]-.5+x
                    hit=query.raycast_closest((float(wx),float(wy),self.nominal_z+.02),(0.,0.,-1.),.045)
                    if not hit['hit'] or str(hit['collision'])!=path:raise ValueError(f'Uneven table collision mismatch: {hit}')
                    error=abs(hit['position'][2]-(self.nominal_z+board.height(x,y)))
                    if error>.00006:raise ValueError(f'Cooked table lost its generated shape: {error} m')
                    errors.append(float(error))
        for y in [Y_BOUNDS[0]+.02,0.,Y_BOUNDS[1]-.02]:
            wx,wy=self.center[0]-y,self.center[1]
            hit=query.raycast_closest((float(wx),float(wy),self.nominal_z+.02),(0.,0.,-1.),.045)
            if self.source.gap>0 and hit['hit']:raise ValueError('Cooked table filled the reference seam gap')
            if self.source.gap==0 and not hit['hit']:raise ValueError('Cooked table has an unexpected seam hole')
        return dict(ray_count=len(errors)+3,max_height_error_m=max(errors))


def pixels_on_surface(pixels,intrinsics,world_camera,surface,offset=.0005):
    pixels=np.asarray(pixels,dtype=float).reshape(-1,2)
    rays=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(intrinsics).T
    directions=rays@world_camera[:3,:3].T;origin=world_camera[:3,3]
    if np.any(abs(directions[:,2])<1e-8):raise ValueError('Camera rays parallel to table')
    t=(surface.nominal_z+offset-origin[2])/directions[:,2]
    for _ in range(30):
        points=origin+t[:,None]*directions
        z=surface.height_xy(points[:,:2],bridge_gap=True)+offset
        if not np.isfinite(z).all():raise ValueError('Detected target is outside uneven table')
        new=(z-origin[2])/directions[:,2]
        if np.max(abs(new-t))<1e-9:t=new;break
        t=new
    if np.any(t<=0):raise ValueError('Uneven table is behind camera')
    return origin+t[:,None]*directions


def fit_contact_plan(plan,model,ratios,surface):
    """Fit nominal pad footprints; actual Z tracking still uses wrist force."""
    from edge_tip_path import transform_points
    from paper_slide import support
    rotation=plan['rotation'];geometry=model.collision_vertices()
    def fit(tcp,angle):
        values={name:angle*ratio for name,ratio in ratios.items()}
        inverse=np.linalg.inv(model.pose('tool0',values))
        minimum=float('inf')
        for name,vertices in geometry:
            if name.startswith('robotiq_'):
                points=transform_points(inverse@model.pose(name,values),vertices)@rotation.T+tcp
                minimum=min(minimum,surface.clearance(points))
        if not np.isfinite(minimum):raise ValueError('No tabletop below gripper footprint')
        fitted=tcp.copy();fitted[2]-=minimum
        return fitted
    _,offset=support(model,ratios,0.,rotation,plan['pad'],front_direction=plan.get('support_direction'))
    plan['tcp']=np.array([fit(p,0.) for p in plan['tcp']])
    plan['contact']=plan['tcp']+rotation@offset
    plan['closure']=[(fit(p,a),a) for p,a in plan['closure']]
    _,closed_offset=support(model,ratios,.7,rotation,plan['pad'],front_direction=plan.get('support_direction'))
    plan['corner']=plan['closure'][-1][0]+rotation@closed_offset
    return plan


def create_cloth_proxy(world,stage,scene,xy,yaw,size,surface):
    import os
    if os.environ.get('FABRIC_DEFORMABLE') == '1':
        if os.environ.get('FABRIC_CLOTH_MODEL','surface')=='volume':
            from volume_cloth import VolumeCloth as PhysicalCloth
        else:
            from surface_cloth import SurfaceCloth as PhysicalCloth
        seed=int(os.environ.get('FABRIC_CLOTH_SEED',surface.source.seed))
        scene.fabric_cloth=PhysicalCloth(world,stage,xy,yaw,size,surface,seed)
        return scene.fabric_cloth
    from pxr import Gf,UsdGeom,Vt
    from isaacsim.core.prims import SingleXFormPrim
    position = np.r_[xy, surface.nominal_z]
    orientation = np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)])
    nx,ny=np.maximum(2,np.ceil(np.asarray(size[:2])/.0025).astype(int)+1)
    x,y=np.meshgrid(np.linspace(-size[0]/2,size[0]/2,nx),np.linspace(-size[1]/2,size[1]/2,ny),indexing='ij')
    local=np.c_[x.ravel(),y.ravel()]
    r=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    world_xy=local@r.T+xy
    z=surface.height_xy(world_xy,bridge_gap=True)+size[2]-surface.nominal_z
    if not np.isfinite(z).all():raise ValueError('Cloth extends beyond generated table')
    vertices=np.c_[local,z].astype(np.float32)
    ids=np.arange(len(vertices)).reshape((nx,ny));a,b,c,d=(v.ravel() for v in (ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]))
    faces=np.r_[np.c_[a,b,c],np.c_[a,c,d]].astype(np.int32)
    UsdGeom.Xform.Define(stage, '/GreenCube')
    mesh=UsdGeom.Mesh.Define(stage,'/GreenCube/Cloth')
    mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateDisplayColorAttr([Gf.Vec3f(1.,1.,1.)])
    root = world.scene.get_object('fabric_proxy')
    if root is None:
        root = world.scene.add(SingleXFormPrim('/GreenCube', name='fabric_proxy',
                                              position=position, orientation=orientation))
    else:
        root.set_world_pose(position=position, orientation=orientation)
        root.set_default_state(position=position, orientation=orientation)
    return root
