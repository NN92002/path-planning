"""Robotiq finger settings matching ur5e_camera_ws/uneven_surface."""
PAD_MATERIAL_NAME='TPU 95A'
GRIPPER_STIFFNESS=3500.
GRIPPER_DAMPING=160.
_RIGHT_BINDINGS={}


def install_pad_material(stage):
    import os
    from pxr import PhysxSchema,Usd,UsdPhysics,UsdShade
    material=UsdShade.Material.Define(stage,'/ContactPadMaterial')
    api=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(0.)
    api.CreateDynamicFrictionAttr(0.)
    api.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr('max')
    grip_material=UsdShade.Material.Define(stage,'/FabricHoldingPadMaterial')
    grip=UsdPhysics.MaterialAPI.Apply(grip_material.GetPrim())
    grip.CreateStaticFrictionAttr(4.);grip.CreateDynamicFrictionAttr(4.);grip.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(grip_material.GetPrim()).CreateFrictionCombineModeAttr('max')
    names={'robotiq_left_inner_finger_pad','robotiq_right_inner_finger_pad'}
    found=set()
    for prim in stage.Traverse():
        if prim.GetName() not in names:continue
        found.add(prim.GetName())
        # Material identity supplied by the user. Contact coefficients remain
        # simulation tuning, not values inferred from Shore A hardness.
        prim.SetCustomDataByKey('padMaterial',PAD_MATERIAL_NAME)
        prim.SetCustomDataByKey('padHardnessScale','Shore A')
        prim.SetCustomDataByKey('padHardness',95)
        prim.SetCustomDataByKey('padSimulationModel','rigid SDF; uncalibrated friction approximation')
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        shapes=[p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if len(shapes)!=1:raise ValueError(f'Expected one contact-pad collider: {prim.GetName()}')
        if os.environ.get('FABRIC_DEFORMABLE','1')!='0':
            # GPU deformables require GPU-compatible rigid colliders. Preserve
            # the custom STL geometry using an SDF instead of a reduced hull.
            UsdPhysics.MeshCollisionAPI.Apply(shapes[0]).CreateApproximationAttr('sdf')
            PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(shapes[0]).CreateSdfResolutionAttr(256)
        if prim.GetName()=='robotiq_left_inner_finger_pad':
            UsdShade.MaterialBindingAPI.Apply(shapes[0]).Bind(material,materialPurpose='physics')
        elif os.environ.get('FABRIC_DEFORMABLE','1')!='0':
            binding=UsdShade.MaterialBindingAPI.Apply(shapes[0]).GetDirectBindingRel('physics')
            _RIGHT_BINDINGS[stage.GetRootLayer().identifier]=(str(shapes[0].GetPath()),list(binding.GetTargets()) if binding else [],bool(binding))
    if found!=names:raise ValueError('Imported custom gripper pads are missing')


def set_holding_friction(stage,holding):
    """Approximate smooth sliding and rubber gripping faces of the same pad."""
    from pxr import UsdShade
    path,targets,existed=_RIGHT_BINDINGS[stage.GetRootLayer().identifier]
    prim=stage.GetPrimAtPath(path)
    binding=UsdShade.MaterialBindingAPI.Apply(prim)
    if holding:
        binding.Bind(UsdShade.Material.Get(stage,'/FabricHoldingPadMaterial'),materialPurpose='physics')
    elif existed:
        binding.GetDirectBindingRel('physics').SetTargets(targets)
    else:
        prim.RemoveProperty('material:binding:physics')
    print('Gripper contact mode: '+('cloth holding' if holding else 'reference sliding'),flush=True)
