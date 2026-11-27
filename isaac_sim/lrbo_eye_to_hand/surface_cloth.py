"""Thin cloth membrane with independent stretch/bend response, not bulk FEM."""
import os
import numpy as np
from physical_cloth import ClothReadback
from cloth_geometry import CornerShape,cloth_grid


class SurfaceCloth(ClothReadback):
    def __init__(self,world,stage,xy,yaw,size,surface,seed):
        from pxr import Gf,UsdGeom,PhysxSchema,Vt
        from omni.physx.scripts import deformableUtils,physicsUtils
        self.world=world;self.stage=stage;self.surface=surface;self.seed=int(seed)
        self.shape=CornerShape.mostly_flat(size,seed)
        self.center=np.r_[xy,surface.nominal_z]
        self.rotation=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
        self.thickness=float(os.environ.get('FABRIC_CLOTH_THICKNESS','.0002'))
        self.youngs_modulus=float(os.environ.get('FABRIC_CLOTH_YOUNG_MODULUS','50000000'))
        self.bend_stiffness=float(os.environ.get('FABRIC_CLOTH_BEND_STIFFNESS','.15'))
        self.contact_margin=float(os.environ.get('FABRIC_CLOTH_CONTACT_MARGIN','.0006'))
        self.density=float(os.environ.get('FABRIC_CLOTH_DENSITY','750'))
        spacing=float(os.environ.get('FABRIC_CLOTH_SPACING','.005'))
        compression=float(os.environ.get('FABRIC_CLOTH_INITIAL_COMPRESSION','0'))
        if not 0<=compression<.1:raise ValueError('Initial cloth compression must be between 0 and 0.1')
        xy_rest,self.faces=cloth_grid(size,spacing)
        local=xy_rest*(1-compression)
        world_xy=local@self.rotation[:2,:2].T+xy
        base=surface.height_xy(world_xy,bridge_gap=True)
        if not np.isfinite(base).all():raise ValueError('Cloth extends beyond table')
        # Start spread flat, with small local corner/edge lifts only.
        # No prescribed displacement or permanent corner pins after release.
        edge_distance=np.min(self.shape.half_size-np.abs(xy_rest),axis=1)
        edge_lift=.0005*np.exp(-(edge_distance/.008)**2)
        vertices=np.c_[local,base-surface.nominal_z+self.thickness/2+self.contact_margin+.0002+self.shape.height(xy_rest)+edge_lift]
        self._initial_sim_points=vertices.copy()
        self.initial_world=vertices@self.rotation.T+self.center
        self.initial_corners_xy=self.shape.corners*(1-compression)@self.rotation[:2,:2].T+xy
        root=UsdGeom.Xform.Define(stage,'/GreenCube')
        physicsUtils.set_or_add_translate_op(root,Gf.Vec3d(*map(float,self.center)))
        physicsUtils.set_or_add_orient_op(root,Gf.Quatf(float(np.cos(yaw/2)),Gf.Vec3f(0,0,float(np.sin(yaw/2)))))
        mesh=UsdGeom.Mesh.Define(stage,'/GreenCube/SimMesh')
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3]*len(self.faces));mesh.CreateFaceVertexIndicesAttr(self.faces.ravel().tolist())
        mesh.CreateDisplayColorAttr([Gf.Vec3f(1,1,1)])
        if not deformableUtils.set_physics_surface_deformable_body(stage,mesh.GetPath()):
            raise RuntimeError('Could not author cloth membrane')
        prim=mesh.GetPrim()
        rest=np.c_[xy_rest,np.zeros(len(xy_rest))].astype(np.float32)
        prim.GetAttribute('omniphysics:restShapePoints').Set(Vt.Vec3fArray.FromNumpy(rest))
        prim.GetAttribute('omniphysics:restBendAnglesDefault').Set('flatDefault')
        prim.ApplyAPI('PhysxSurfaceDeformableBodyAPI')
        settings={'selfCollision':True,'enableSpeculativeCCD':True,'solverPositionIterationCount':64,
                  'collisionPairUpdateFrequency':4,'collisionIterationMultiplier':4,
                  'maxLinearVelocity':.24,'linearDamping':2.}
        for name,value in settings.items():prim.GetAttribute('physxDeformableBody:'+name).Set(value)
        material='/ClothMaterial'
        if not deformableUtils.add_surface_deformable_material(stage,material,density=self.density,
                static_friction=1.2,dynamic_friction=.9,youngs_modulus=self.youngs_modulus,
                poissons_ratio=.2,surface_thickness=self.thickness,surface_bend_stiffness=self.bend_stiffness):
            raise RuntimeError('Could not create cloth membrane material')
        mat=stage.GetPrimAtPath(material);mat.ApplyAPI('PhysxSurfaceDeformableMaterialAPI')
        mat.GetAttribute('physxDeformableMaterial:elasticityDamping').Set(.1)
        mat.GetAttribute('physxDeformableMaterial:bendDamping').Set(.5)
        physicsUtils.add_physics_material_to_prim(stage,prim,material)
        collision=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateRestOffsetAttr(self.thickness/2+self.contact_margin);collision.CreateContactOffsetAttr(.002)
        self.skin=None;self.node_pair_count=None;self.points=None;self.corner_ids=None
        self.previous=None;self.previous_time=None;self.stable_since=None
        self.ready=False;self.last_error=None;self._reported=False
        print(f'Surface cloth: {len(vertices)} vertices, {len(self.faces)} triangles; thickness={self.thickness*1000:.2f} mm; '
              f'areal mass={self.density*self.thickness*1000:.1f} g/m2; stretch E={self.youngs_modulus:g}; '
              f'bend={self.bend_stiffness:g}; flat rest bending, no fixed curl',flush=True)

    def grasp_points(self):
        return self.full_points[self.faces].mean(axis=1)
