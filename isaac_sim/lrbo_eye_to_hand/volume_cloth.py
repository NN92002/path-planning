"""Thin FEM sheet with a curled three-dimensional elastic rest shape."""
import os
import numpy as np
from physical_cloth import ClothReadback
from cloth_geometry import CornerShape,cloth_grid,extrude_sheet,tetra_material_points


class VolumeCloth(ClothReadback):
    def __init__(self,world,stage,xy,yaw,size,surface,seed):
        from pxr import Gf,UsdGeom,PhysxSchema,Vt
        from omni.physx.scripts import deformableUtils,physicsUtils
        self.world=world;self.stage=stage;self.surface=surface;self.seed=int(seed)
        self.shape=CornerShape.random(size,seed)
        self.center=np.r_[xy,surface.nominal_z]
        self.rotation=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
        local,faces=cloth_grid(size,spacing=float(os.environ.get('FABRIC_TEST_CLOTH_SPACING','.008')))
        world_xy=local@self.rotation[:2,:2].T+xy
        base=surface.height_xy(world_xy,bridge_gap=True)
        if not np.isfinite(base).all():raise ValueError('Cloth extends beyond table')
        self.thickness=float(os.environ.get('FABRIC_CLOTH_THICKNESS','.002'))
        vertices=np.c_[local,base-surface.nominal_z+self.thickness/2+.0006+self.shape.height(local)+float(os.environ.get('FABRIC_TEST_DROP_HEIGHT','0'))]
        self.initial_world=vertices@self.rotation.T+self.center
        self.initial_corners_xy=self.shape.corners@self.rotation[:2,:2].T+xy
        root=UsdGeom.Xform.Define(stage,'/GreenCube')
        physicsUtils.set_or_add_translate_op(root,Gf.Vec3d(*map(float,self.center)))
        physicsUtils.set_or_add_orient_op(root,Gf.Quatf(float(np.cos(yaw/2)),Gf.Vec3f(0,0,float(np.sin(yaw/2)))))
        points,tets=extrude_sheet(vertices,faces,self.thickness)
        self.tets=tets
        self._initial_sim_points=points.copy()
        mesh=UsdGeom.TetMesh.Define(stage,'/GreenCube/SimMesh')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateTetVertexIndicesAttr(Vt.Vec4iArray.FromNumpy(tets))
        mesh.CreateOrientationAttr('rightHanded')
        if not deformableUtils.set_physics_volume_deformable_body(stage,mesh.GetPath()):
            raise RuntimeError('Could not author thin FEM cloth')
        mesh.CreateDisplayColorAttr([Gf.Vec3f(1,1,1)])
        mesh.CreatePurposeAttr('guide')
        self.skin=UsdGeom.Mesh.Define(stage,'/GreenCube/Cloth')
        self.skin.CreateSubdivisionSchemeAttr('none');self.skin.CreateDoubleSidedAttr(True)
        self.skin.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        surface_faces=np.asarray(mesh.GetSurfaceFaceVertexIndicesAttr().Get(),dtype=np.int32)
        self.skin.CreateFaceVertexCountsAttr([3]*len(surface_faces))
        self.skin.CreateFaceVertexIndicesAttr(surface_faces.ravel().tolist())
        self.skin.CreateDisplayColorAttr([Gf.Vec3f(1,1,1)])
        prim=mesh.GetPrim();prim.ApplyAPI('PhysxBaseDeformableBodyAPI')
        settings={'selfCollision':True,'solverPositionIterationCount':int(os.environ.get('FABRIC_CLOTH_SOLVER_ITERATIONS','128')),'maxLinearVelocity':.36,'linearDamping':1.}
        for name,value in settings.items():prim.GetAttribute('physxDeformableBody:'+name).Set(value)
        material='/ClothMaterial'
        self.youngs_modulus=float(os.environ.get('FABRIC_CLOTH_YOUNG_MODULUS','2000000'))
        if not deformableUtils.add_deformable_material(stage,material,density=250.,static_friction=1.2,
                dynamic_friction=.9,youngs_modulus=self.youngs_modulus,poissons_ratio=.3):
            raise RuntimeError('Could not create FEM cloth material')
        physicsUtils.add_physics_material_to_prim(stage,prim,material)
        collision=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateRestOffsetAttr(.0001);collision.CreateContactOffsetAttr(.0015)
        self.node_pair_count=len(vertices)
        self.view=None;self.points=None;self.corner_ids=None;self.previous=None;self.previous_time=None
        self.stable_since=None;self.ready=False;self.last_error=None;self._reported=False
        print(f'Volume cloth authored: {len(points)} nodes, {len(tets)} tetrahedra; rest corner lift mm={(self.shape.heights*1000).round(2).tolist()}',flush=True)

    def grasp_points(self):
        # A fixed tetrahedron barycentre is a real material coordinate under
        # linear FEM interpolation, including contact between sparse vertices.
        return tetra_material_points(self.full_points,self.tets)
