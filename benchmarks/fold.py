"""Time a complete three-grasp T-shirt fold in one headless Isaac Sim process."""

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

ARM = "/World/Franka"
CLOTH = "/World/Shirt"
SCENE = "/World/Physics"


def _robot(stage, path, fold):
    from franka import BASE, DOFS, LINKS
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    robot = UsdGeom.Xform.Define(stage, ARM).GetPrim()
    robot.GetReferences().AddReference(str(path.resolve(strict=True)))
    robot.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*BASE))
    # Share one palm and eight finger proxies across all runs.
    # Keep the visual meshes and the original arm mass properties.
    for name in LINKS[-3:]:
        geom = stage.GetPrimAtPath(f"{ARM}/{name}/geometry")
        geom.SetInstanceable(False)
        for p in Usd.PrimRange(geom):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
    joints = {p.GetName(): p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.Joint)}
    for i, name in enumerate(DOFS):
        prim = joints[name]
        angular = i < 7
        kind = "angular" if angular else "linear"
        initial = float(fold.joints[0, i])
        if angular:
            initial = float(np.degrees(initial))
        prim.GetAttribute(f"state:{kind}:physics:position").Set(initial)
        if i == 8:  # The second finger mimics the first.
            continue
        drive = UsdPhysics.DriveAPI(prim, kind)
        drive.GetTargetPositionAttr().Set(initial)
        drive.GetStiffnessAttr().Set(1000.0 if angular else 12000.0)
        drive.GetDampingAttr().Set(12.0 if angular else 90.0)
    # Gravity compensation for the position controller.
    for link in LINKS:
        p = stage.GetPrimAtPath(f"{ARM}/{link}")
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
    PhysxSchema.PhysxArticulationAPI.Apply(robot).CreateSolverPositionIterationCountAttr(8)


def _collision(stage, fold):
    from franka import LINKS
    from omni.physx.scripts import physicsUtils
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    rubber = UsdShade.Material.Define(stage, "/World/Grip")
    mat = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    mat.CreateDynamicFrictionAttr(0.8)
    mat.CreateStaticFrictionAttr(0.8)
    PhysxSchema.PhysxMaterialAPI.Apply(rubber.GetPrim()).CreateFrictionCombineModeAttr("max")
    paths = []
    for i, box in enumerate(fold.boxes):
        if box.link == LINKS[8]:
            path = f"{ARM}/{box.link}/PalmProxy"
        elif box.link:
            path = f"{ARM}/{box.link}/Pad{i % 4}"
        else:
            path = ["/World/Table", "/World/Floor"][i - 8]
        paths.append(path)
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*box.center))
        cube.AddOrientOp().Set(Gf.Quatf(float(box.xyzw[3]), Gf.Vec3f(*map(float, box.xyzw[:3]))))
        cube.AddScaleOp().Set(Gf.Vec3f(*map(float, box.half * 2)))
        if box.link:
            cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        p = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(p)
        col = PhysxSchema.PhysxCollisionAPI.Apply(p)
        col.CreateRestOffsetAttr(0.007)
        col.CreateContactOffsetAttr(0.009)
        physicsUtils.add_physics_material_to_prim(stage, p, rubber.GetPath())
    # Contact offsets are set for cloth thickness. The source motion keeps
    # the actual pads clear of the table, closer than the sum of these offsets.
    for i, name in enumerate(LINKS):
        targets = []
        if i < 2:
            targets.append("/World/Floor")
        if i >= 9:
            targets.append("/World/Table")
        if targets:
            prim = stage.GetPrimAtPath(f"{ARM}/{name}")
            UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(targets)
    return paths


def build(stage, robot, fold, solver):
    from com.hcltech.rice import ovnedo
    from franka import HZ
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    scene = UsdPhysics.Scene.Define(stage, SCENE)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    api.CreateTimeStepsPerSecondAttr(HZ)
    _robot(stage, robot, fold)
    paths = _collision(stage, fold)
    shirt = UsdGeom.Mesh.Define(stage, CLOTH)
    shirt.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(fold.vertices))
    shirt.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(fold.triangles), 3, np.int32)))
    shirt.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(fold.triangles.ravel()))
    shirt.CreateSubdivisionSchemeAttr("none")
    shirt.CreateDoubleSidedAttr(True)
    prim = shirt.GetPrim()
    if solver == "pr8":
        prim.CreateRelationship("nedo:articulation").SetTargets([ARM])
        return prim
    ovnedo.set_solver(
        prim, solver, colliders=paths, articulation=ARM, iterations=5, substeps=1, feedback=True
    )
    if solver == "physx":
        prim.GetAttribute("physxDeformableBody:enableSpeculativeCCD").Set(True)
        prim.GetAttribute("physxDeformableBody:maxLinearVelocity").Set(4.0)
    return prim


def measure(prim, fold, device, solver):
    import torch
    import warp as wp
    from com.hcltech.rice import ovnedo
    from com.hcltech.rice.ovnedo.extension import runtime
    from franka import DOFS, DT, LINKS
    from isaacsim.core.simulation_manager import SimulationEvent
    from isaacsim.core.simulation_manager import SimulationManager as SM

    SM.setup_simulation(dt=DT, device=device)
    SM.enable_fabric(True)
    SM.initialize_physics()
    sim = SM.get_physics_simulation_view()
    arm = sim.create_articulation_view(ARM)
    if str(sim.device) != device or list(arm.shared_metatype.link_names) != LINKS:
        raise RuntimeError("Unexpected PhysX device or Franka link order")
    if solver == "pr8":
        from pr8 import NewtonSession

        runtime().session = NewtonSession(prim, fold)
        cloth = runtime().session.bindings[CLOTH]
    else:
        if ovnedo.get_solver(prim) != solver:
            raise RuntimeError("Unexpected deformable solver")
        cloth = ovnedo.view(prim)
    if solver == "physx":
        # Restore the rest state after the native PhysX initialization steps.
        cloth.set_simulation_nodal_positions(fold.vertices[None])
        cloth.set_simulation_nodal_velocities(np.zeros_like(fold.vertices[None]))

    order = [DOFS.index(name) for name in arm.shared_metatype.dof_names]
    targets = [
        wp.array(np.ascontiguousarray(x[:, None, order]), dtype=wp.float32, device=device)
        for x in (fold.joints, fold.velocities)
    ]
    ids = wp.array([0], dtype=wp.int32, device=device)
    step = 0

    def drive(dt, context):
        nonlocal step
        arm.set_dof_position_targets(targets[0][step + 1], ids)
        arm.set_dof_velocity_targets(targets[1][step + 1], ids)
        step += 1

    samples = range(0, fold.steps + 1, 10)
    x = torch.empty((len(samples), *fold.vertices.shape), device="cuda:0")
    links = torch.empty((len(samples), len(LINKS), 7), device="cuda:0")

    def sample(i):
        x[i].copy_(cloth.get_simulation_nodal_positions()[0])
        links[i].copy_(wp.to_torch(arm.get_link_transforms())[0])

    sample(0)
    if not np.array_equal(x[0].cpu().numpy(), fold.vertices) or torch.count_nonzero(
        cloth.get_simulation_nodal_velocities()
    ):
        raise RuntimeError("Unexpected initial shirt state")
    uid = SM.register_callback(drive, SimulationEvent.PHYSICS_PRE_STEP)
    try:
        torch.cuda.synchronize()
        start = perf_counter()
        for i, tick in enumerate(samples[1:], 1):
            SM.step(steps=10)
            sample(i)
            if tick % 100 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        wall = perf_counter() - start
    finally:
        SM.deregister_callback(uid)
    session = runtime().session
    if session:
        session.check()
    if step != fold.steps or (session and session.frame != step):
        raise RuntimeError("Incomplete fold")
    if not torch.isfinite(x).all() or not torch.isfinite(links).all():
        raise FloatingPointError("Invalid robot or cloth state")
    return wall, x.cpu().numpy(), links.cpu().numpy()


def score(fold, x):
    """Track both sleeves and the collar by their rest vertex indices."""
    from franka import TABLE

    rest = fold.vertices
    area = np.prod(np.ptp(x[-1, :, :2], axis=0)) / np.prod(np.ptp(rest[:, :2], axis=0))
    times = fold.source_times[::10]
    patches = [
        (rest[:, 0] > 0.28, 4, 7.5, 0, -1, 0.18),
        (rest[:, 0] < -0.28, 15, 18.5, 0, 1, 0.18),
        ((rest[:, 1] < -0.76) & (abs(rest[:, 0]) < 0.07), 25, 29.5, 1, 1, 0.20),
    ]
    placed = 0
    for mask, t0, t1, axis, sign, minimum in patches:
        center = x[:, mask].mean(axis=1)
        lift = center[(times >= t0) & (times <= t1), 2].max() - TABLE
        travel = sign * (center[-1, axis] - center[0, axis])
        if lift >= 0.06 and travel >= minimum:
            placed += 1
    z = x[-1, :, 2] - TABLE
    passed = placed == 3 and area <= 0.5 and z.min() >= -0.005 and z.max() <= 0.12
    return {"placed": placed, "footprint_pct": round(float(100 * area), 3), "passed": bool(passed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("franka", type=Path, help="Folder with body.npz and garment.npz")
    parser.add_argument("robot", type=Path, help="Isaac Sim 6.2 FrankaPanda/franka.usd")
    parser.add_argument(
        "--case", choices=("nedo-cpu", "nedo-gpu", "physx-gpu", "pr8-gpu"), default="nedo-gpu"
    )
    parser.add_argument("--csv", type=Path, help="Append one row to this file")
    args = parser.parse_args()
    sys.argv[1:] = []
    from isaacsim import SimulationApp

    root = Path(__file__).resolve().parents[1]
    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "extra_args": [
                "--ext-folder",
                str(root / "exts"),
                "--enable",
                "com.hcltech.rice.ovnedo",
                "--/exts/com.hcltech.rice.ovnedo/publish_fabric=false",
                "--/exts/com.hcltech.rice.ovnedo/show_properties=false",
                "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            ],
        }
    )
    try:
        import omni.usd
        from com.hcltech.rice.ovnedo.extension import runtime
        from franka import HZ, load_fold

        solver, rigid = args.case.split("-")
        fold = load_fold(args.franka)
        prim = build(omni.usd.get_context().get_stage(), args.robot, fold, solver)
        wall, x, _ = measure(prim, fold, "cuda:0" if rigid == "gpu" else "cpu", solver)
        runtime().release()
        result = dict(
            case=args.case,
            steps=fold.steps,
            hz=HZ,
            wall_s=round(wall, 6),
            ms_per_step=round(1000 * wall / fold.steps, 6),
            realtime=round(fold.steps / (HZ * wall), 6),
            **score(fold, x),
        )
        if args.csv:
            with args.csv.open("a", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(result), lineterminator="\n")
                if not file.tell():
                    writer.writeheader()
                writer.writerow(result)
        print(json.dumps(result), flush=True)
    except Exception:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
