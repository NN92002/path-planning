"""Headless integration check of the real FEM sheet on a seeded uneven table."""
import os
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'enable_cameras':False})
exit_code=0
try:
    import json
    from pathlib import Path
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from workspace_surface import WorkspaceSurface
    if os.environ.get('FABRIC_CLOTH_MODEL','surface')=='volume':
        from volume_cloth import VolumeCloth as PhysicalCloth
    else:
        from surface_cloth import SurfaceCloth as PhysicalCloth
    seed=int(os.environ.get('FABRIC_SURFACE_SEED','1002'))
    world=World(physics_dt=1/240,rendering_dt=1/60,backend='numpy',sim_params={'use_gpu_pipeline':False})
    physics=world.get_physics_context();physics.enable_gpu_dynamics(True);physics.set_broadphase_type('GPU')
    stage=omni.usd.get_context().get_stage()
    surface=WorkspaceSurface(seed);surface.install(stage)
    world.scene.add_default_ground_plane()
    cloth=PhysicalCloth(world,stage,np.asarray(json.loads(os.environ.get('FABRIC_CHECK_CENTER','[0.4869231488484719,0.007205407713074423]'))),np.radians(float(os.environ.get('FABRIC_CHECK_YAW','-9.8'))),[.5,.25],surface,seed)
    world.reset()
    recording=None
    if os.environ.get('FABRIC_CHECK_RECORDING')=='1':
        from isaacsim.sensors.camera import Camera
        from motion_recording import MotionRecording
        from pxr import UsdLux
        light=UsdLux.DomeLight.Define(stage,'/ReviewTestLight');light.CreateIntensityAttr(1000.)
        camera=Camera(prim_path='/World/ReviewTestSource',position=np.array([.45,0.,1.]),resolution=(640,480))
        camera.set_focal_length(4.324)
        camera.set_horizontal_aperture(3.67)
        camera.set_clipping_range(.01,5.)
        camera.initialize()
        camera.set_world_pose(np.array([.45,0.,1.]),np.array([1.,0.,0.,0.]),camera_axes="usd")
        recording=MotionRecording(camera,stage,Path(__file__).resolve().parents[2])
        recording.start(world.current_time)
    worst_solid_clearance=float("inf")
    ready_seen=False
    for i in range(241 if recording is not None else 961):
        world.step(render=recording is not None)
        if recording is not None:recording.tick(world.current_time)
        if i%12==0:
            cloth.poll(world.current_time)
            ready_seen=ready_seen or cloth.ready
            # Also sample triangle interiors so a vertex-only check cannot
            # hide cloth faces cutting into the higher side of a table seam.
            from physical_cloth import solid_underside_clearance
            worst_solid_clearance=min(worst_solid_clearance,solid_underside_clearance(
                surface,cloth.snapshot(),cloth.thickness,
                cloth.faces if getattr(cloth,'node_pair_count',None) is None else None))
    if recording is not None:
        recording.stop(world.current_time,'physics integration check complete')
        assert recording.frames>=100,'MP4 is missing frames'
        print(f'MP4 CHECK PASSED: {recording.frames} frames; {recording.path}',flush=True)
    if os.environ.get('FABRIC_CHECK_RESET')=='1':
        initial=cloth._initial_sim_points@cloth.rotation.T+cloth.center
        for repeat in range(2):
            cloth.reset()
            error=float(np.linalg.norm(cloth.full_points-initial,axis=1).max())
            assert error<.001,f'Cloth reset did not restore native geometry: {error}'
            assert not cloth.ready,'Reset must invalidate settling readiness'
            for step in range(961):
                world.step(render=False)
                if step%12==0:
                    cloth.poll(world.current_time)
                    if cloth.ready:break
            assert cloth.ready,'Reset cloth did not settle again'
            print(f'CLOTH RESET CHECK PASSED: repeat={repeat+1}; max initial-node error={error*1000:.3f} mm',flush=True)
    if os.environ.get('FABRIC_CHECK_RESPAWN')=='1':
        from cloth_spawn import regenerate_cloth
        rng=np.random.default_rng(1234)
        for repeat in range(2):
            old_center=cloth.center.copy();old_seed=cloth.seed
            cloth=regenerate_cloth(world,stage,cloth,[.45,0],[1.4,1.],rng)
            assert np.linalg.norm(cloth.center[:2]-old_center[:2])>=.02
            assert cloth.seed!=old_seed
            for step in range(961):
                world.step(render=False)
                if step%12==0:
                    cloth.poll(world.current_time)
                    if cloth.ready:break
            assert cloth.ready,'Newly generated cloth did not settle'
            print(f'CLOTH RESPAWN CHECK PASSED: repeat={repeat+1}; new center={cloth.center.tolist()}',flush=True)
    points=cloth.snapshot()
    gap=points[:,2]-surface.height_xy(points[:,:2],bridge_gap=True)
    report=dict(seed=seed,ready=bool(ready_seen),ready_at_finish=bool(cloth.ready),corner_gaps_mm=cloth.corner_gaps_mm().tolist(),
                minimum_material_midpoint_gap_mm=float(np.min(gap)*1000),
                worst_solid_underside_clearance_mm=worst_solid_clearance*1000,
                surface_gap_percentiles_mm=np.percentile(gap*1000,[0,25,50,75,95,100]).tolist(),
                gpu_dynamics=bool(physics.is_gpu_dynamics_enabled()),model=type(cloth).__name__,thickness_m=cloth.thickness,
                youngs_modulus_pa=cloth.youngs_modulus)
    output=Path(__file__).resolve().parents[2]/'.local'/f'cloth_physics_{seed}.json'
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    print('CLOTH PHYSICS RESULT: '+json.dumps(report),flush=True)
    assert report['gpu_dynamics'] and report['ready'],'Physical cloth did not settle'
    assert report['worst_solid_underside_clearance_mm']>=-.05,'Cloth underside penetrated solid tabletop'
except Exception:
    import traceback
    traceback.print_exc()
    exit_code=1
finally:
    app.close(exit_code=exit_code)
