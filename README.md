<h1 align="center">ovnedo</h1>

<p align="center">
  <strong>NeDO cloth and soft solids for Isaac Sim</strong>
</p>

<p align="center">
  <a href="https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_workstation.html"><img src="https://img.shields.io/badge/Isaac_Sim-6.2-76B900?style=flat-square&amp;logo=nvidia&amp;logoColor=white" alt="Isaac Sim 6.2"></a>
  <a href="exts/com.hcltech.rice.ovnedo/config/extension.toml"><img src="https://img.shields.io/badge/Kit_extension-0.5.0-242424?style=flat-square" alt="Kit extension 0.5.0"></a>
  <a href="install.py"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.12"></a>
  <a href="https://zhoujingyu.com/nedo.pdf"><img src="https://img.shields.io/badge/Paper-NeDO-282828?style=flat-square" alt="NeDO paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4C76BA?style=flat-square" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#grab-and-cut">Grab and cut</a> · <a href="#folding-benchmark">Folding benchmark</a> · <a href="#acknowledgments">Citation</a>
</p>

[![A Franka gripper lifts the sleeve of a blue HCLTech T-shirt in Isaac Sim](docs/ovnedo.jpg)](docs/isaac-sim.png)

Simulate, grab and cut cloth or soft solids in Isaac Sim. NeDO runs on CUDA, with PhysX driving the robot and rigid bodies. Assign the solver in **Property** and save the settings with the USD stage.

## Quickstart

Use [Isaac Sim 6.2](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_workstation.html) on Linux x86-64 with an NVIDIA RTX GPU. Download the [0.5.0 ZIP](https://github.com/hcltech-robotics/ovnedo/releases/download/v0.5.0/com.hcltech.rice.ovnedo-0.5.0.zip) or clone the repository. Run these commands from the `ovnedo` folder, setting `ISAAC_SIM_DIR` to your installation path.

```bash
export ISAAC_SIM_DIR="$HOME/isaacsim"
"$ISAAC_SIM_DIR/python.sh" install.py
"$ISAAC_SIM_DIR/isaac-sim.sh" --ext-folder "$PWD/exts" --enable com.hcltech.rice.ovnedo
```

The [solver source](exts/com.hcltech.rice.ovnedo/com/hcltech/rice/ovnedo/nedo) ships with the extension. The installer adds Triton 3.6.0 and the [NeDO weights](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933/checkpoints) locally. The source data restricts the **weights to research use only**. The code is licensed under [Apache 2.0](LICENSE).

**Omniverse Kit** · To load ovnedo on startup, open **Window → Extensions → Settings** in Isaac Sim. Add the absolute path to the package’s `exts` folder under [Extension Search Paths](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/extensions_advanced.html#extension-search-paths). Search for `ovnedo` and turn on **Enabled** and **Autoload**.

### Apply NeDO

1. Stop the timeline. Use a Z-up stage in metres with one **Physics Scene**.
2. Select a triangulated `Mesh` for cloth or a `TetMesh` for a solid. Both work without textures, UVs or a robot.
3. In **Property**, choose **Add → Physics → NeDO Deformable**. Check **Contact → Colliders** if you want rigid contacts. NeDO finds existing colliders on first assignment.
4. Press **Play**. The first run compiles the CUDA kernels. **Stop** restores the rest shape and unlocks **Deformable → Solver** to switch between **NeDO**, **PhysX** and **Off**.

![Add NeDO from the Physics menu and edit the deformable in the Property window](docs/properties.png)

## Grab and cut

Select the deformable. In **Property → Deformable → Viewport**, choose a tool. Right-click in the viewport to exit.

- **Grab** · During playback, drag a free patch and release it. The surrounding mesh deforms with the patch.
- **Cut** · Drag a line across the object. The line defines a plane through the entire selected mesh. During playback, the pieces keep moving independently until **Stop**. With the timeline stopped, the cut edits the rest mesh. Use **Undo** to reverse it or save the stage to keep it.

![A cut line across cloth, a lifted cloth section and a split tetrahedral solid in the Isaac Sim viewport](docs/cutting.png)

<details>
<summary>Python in the Isaac Sim Script Editor</summary>

With one mesh selected and the timeline stopped, pin its first node and enable NeDO.

```python
import omni.usd
from com.hcltech.rice import ovnedo

ctx = omni.usd.get_context()
(path,) = ctx.get_selection().get_selected_prim_paths()
prim = ctx.get_stage().GetPrimAtPath(path)
ovnedo.set_solver(prim, "nedo", pinned=[0], iterations=5)
```

Press **Play**. Grab node 1 and lift it 5 cm over the next physics steps.

```python
body = ovnedo.view(prim)
handle = body.grab(1)
handle.move(handle.start + (0.0, 0.0, 0.05))
```

After the patch moves, run the next block to release it and cut through the middle of its current X range. Positions are in world metres.

```python
handle.release()
xyz = body.get_simulation_nodal_positions()[0].clone()
x = xyz[:, 0]
mid = ((x.min() + x.max()) * 0.5).item()
cut = ovnedo.cut(prim, point=(mid, 0, 0), normal=(1, 0, 0))
body = ovnedo.view(prim)
```

Reacquire the view after a cut or restart. `cut.parents` maps the new elements to their original cells. Use `cut.interpolate(values)` to transfer a floating-point field with one entry per original node.

For scripted deformation, clone `body.get_simulation_nodal_kinematic_targets()`, edit its `[1, nodes, 4]` values and pass the tensor to `body.set_simulation_nodal_kinematic_targets(targets)`. The first three channels give the world position in metres. Set the last channel to `0` to drive a node or `1` to release it.

</details>

## Folding benchmark

A Franka Panda folds both sleeves inward, then brings the collar to the hem. Both views show the same [Isaac Sim run](docs/isaac-sim.png) at 4× speed, captured with ovnedo 0.2.0 and CPU arm physics.

![A Franka folds the blue HCLTech T-shirt in three grasps, seen from the side and overhead](docs/fold.gif)

With CPU arm physics, ovnedo 0.5.0 ran the 34.03 s sequence in a median **6.00 s** (5.68× real time), cutting wall time by **27.8%** from 0.2.0. With GPU arm physics, the median fell **8.2%** to **18.43 s**. Newton PR #8 took **31.31 s** with the same GPU arm.

[![Median wall time, step cost, simulation speed and completed folds by solver and arm device](benchmarks/timings.png)](benchmarks/timings.png)

[64 runs](benchmarks/results.csv) · [32 baseline runs](benchmarks/baseline.csv) · [Benchmark code](benchmarks/fold.py) · [Newton-Neural PR #8](https://github.com/newton-physics/newton-neural/pull/8) at [`a0099d8d`](https://github.com/newton-physics/newton-neural/commit/a0099d8d2faeb7fc177c76e8a40367f9f275c210)

<details>
<summary>Method and reproduction</summary>

We tested Isaac Sim 6.2.0-rc.14 on Ubuntu 22.04 with an NVIDIA RTX PRO 6000 Blackwell Workstation Edition and an Intel Core Ultra 9 285. NeDO always runs on CUDA. The CPU or GPU suffix selects the PhysX device for the arm.

Each run starts a fresh headless process with the same 6,436 vertices, 12,736 triangles, five solver iterations, gripper shapes and joint targets. The Newton comparison uses Newton 1.8.0 and PR #8’s `SolverNeDO` with compiled FP16 inference, spatial hashing and two-way contact with the PhysX arm.

The timer covers 10,210 steps at 300 Hz, including control and 30 Hz state sampling. CUDA synchronizes at both ends and every 100 steps. Setup, compilation, rendering and scoring are outside the timer. Medians cover all 16 runs per configuration, including any missed folds. We rotated the four current cases through all four positions. Each ovnedo run was paired with the same arm device on 0.2.0, alternating which version ran first.

A fold passes when all three regions lift at least 6 cm, each sleeve finishes at least 18 cm inward and the collar moves at least 20 cm toward the hem. The final XY bounding box must cover at most half its original area, with all vertices between 5 mm below and 120 mm above the tabletop.

To run the benchmark, download the [NeDO examples](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933#examples) and the [Isaac Sim 6.2 assets](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/accessing_assets.html#local-asset-packs). Point `motion` at the folder containing `body.npz` and `garment.npz`. Keep the full `FrankaPanda` directory with its referenced files.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
motion=/path/to/nedo-examples/franka
robot=/path/to/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd

# Only the pr8-gpu comparison needs Newton.
"$ISAAC_SIM_DIR/python.sh" -m pip --isolated install --no-deps --no-cache-dir \
  --target benchmarks/pip_prebundle -r benchmarks/requirements.txt

# Replay the 64 current runs. Each result appends to runs.csv.
(
  set -e
  for mode in $(cut -d, -f1 benchmarks/results.csv | tail -n +2); do
    "$ISAAC_SIM_DIR/python.sh" benchmarks/fold.py "$motion" "$robot" \
      --case "$mode" --csv runs.csv
  done
)
```

For the baseline, use a separate 0.2.0 installation and the case names in [baseline.csv](benchmarks/baseline.csv).

</details>

## Acknowledgments

ovnedo implements [*Neural Deformable Optimizer*](https://zhoujingyu.com/nedo.pdf) by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen (2026). We adapted the [reference implementation](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933) for Isaac Sim, adding PhysX contact feedback, strain limiting, interactive cuts and tuned CUDA kernels.

If you use ovnedo in your research, please cite [the original paper](https://zhoujingyu.com/nedo/#bibtex) and [this implementation](https://github.com/hcltech-robotics/ovnedo/releases/tag/v0.5.0).

```bibtex
@software{hcltech2026ovnedo,
  author  = {{HCLTech Robotics}},
  title   = {ovnedo: {NeDO} for {NVIDIA Isaac Sim}},
  version = {0.5.0},
  year    = {2026},
  url     = {https://github.com/hcltech-robotics/ovnedo/releases/tag/v0.5.0}
}
```
