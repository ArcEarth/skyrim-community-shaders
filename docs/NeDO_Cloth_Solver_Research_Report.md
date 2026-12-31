# NeDO (Neural Deformable Optimizer) — Feasibility & Implementation Guide for Skyrim CS Cloth Simulation

**Prepared for:** Main agent / future solver upgrade phase (post-framework stabilization)  
**Target codebase:** `build/wt-cloth` (`ClothSimulation` D3D11 SM 5.0 compute pipeline + `tools/cloth-workbench`)  
**Date:** 2026-12-31

---

## 1. Executive Summary

**NeDO (*Neural Deformable Optimizer*)** — developed by Jingyu Zhou et al. (Dalian University of Technology & NVIDIA, `arXiv:2612.31513`) — is a learned iterative physics optimizer for cloth and deformable simulation. Unlike pose-driven neural deformers (e.g., Unreal ML Deformer / Neural Morph Model) that require per-outfit training and break under BodySlide morphs or external forces, NeDO is a **~114K-parameter graph neural network** (~225 KB FP16 / ~450 KB FP32) that replaces the inner iteration of XPBD / VBD / Newton solvers.

**Why it fits Skyrim Community Shaders exceptionally well:**
1. **Zero ML runtime dependencies:** Runs in **pure handwritten D3D11 SM 5.0 HLSL compute shaders** (proven by multiple handwritten WebGPU/WGSL ports running 60+ FPS in browsers), working identically on AMD (RX 9070 XT), NVIDIA, and Intel GPUs.
2. **Zero per-outfit training & 100% BodySlide/RaceMenu morph-agnostic:** One single shared ~225–450 KB weight buffer works zero-shot on *any* modded NIF, BodySlide preset, `_0`/`_1` weight, multi-layer dress, or cape because the network only reads **local physical energy gradients** — never vertex IDs, rest shapes, or material IDs.
3. **Unlocks un-decimated high-res hero dresses:** Converges orders of magnitude faster than XPBD/VBD on dense meshes (5K–15K verts), enabling direct full-resolution simulation without proxy decimation or rubbery stretching.
4. **License-clean path:** Upstream code (`zhojyu/nedo`) is **Apache 2.0** (GPL-3.0 compatible), and a license-clean checkpoint with flat GPU-ready binary weights (`nedo_weights.bin`) + golden numerical test vectors already exists on Hugging Face (`felidai-studio/nedo-clean-v1`), alongside upstream pretrained weights for prototyping.

---

## 2. Primary Pointers & Reference Implementations

### Official Research & Upstream Code
- **Paper:** *Neural Deformable Optimizer* — `arXiv:2612.31513 [cs.GR]`
- **Official Project Page & Interactive WebGPU Demo:** <https://zhoujingyu.com/nedo>
- **Official GitHub Repo (Apache 2.0):** <https://github.com/zhojyu/nedo> *(standalone solver + Newton Physics `SolverNeDO` integration)*

### WebGPU / WGSL Compute-Shader Ports (Best Direct Blueprints for HLSL)
- **`wrong-nebula/tinyNeDO`:** <https://github.com/wrong-nebula/tinyNeDO>  
  Compact browser WebGPU port implementing a 3-level multigrid FP16 NeDO variant for real-time cloth, soft bodies, and hair entirely in GPU compute shaders.
- **`scottstts/NeDO-Web-Sim`:** <https://github.com/scottstts/NeDO-Web-Sim>  
  Handwritten WGSL WebGPU compute-shader deformation & rigid-body simulation library for Three.js.

### Pretrained Weights & Shader Verification Assets
- **License-Clean Weights + Flat Binary SSBO + Golden Vectors:** <https://huggingface.co/felidai-studio/nedo-clean-v1>  
  Includes PyTorch checkpoint (`nedo_clean_v1.pt`), flat little-endian float32 `nedo_weights.bin` ready for GPU structured buffers, exact math specification, and golden test vectors to verify our HLSL forward pass to `1e-5` precision.
- **Portable Multi-Backend Preconditioners:** <https://huggingface.co/M31-Labs/eos-nedo>  
  Graph-structured quasi-Newton NeDO variants targeting StVK / Neo-Hookean shells across CUDA, Metal, and WGSL.
- **Other Reference Ports:** Blender addon (<https://github.com/Ni-zav/nedo-blender>), CPU/WASM port (<https://huggingface.co/darkaIO/nedo-full-cpu>).

---

## 3. Technical Architecture (How NeDO Works)

### Core Loop (Implicit Euler Incremental Potential Minimization)
Instead of predicting next-frame vertex positions in one shot, NeDO minimizes the Implicit Euler incremental potential $E(\mathbf{x})$ iteratively:

$$E(\mathbf{x}) = \frac{1}{2} (\mathbf{x} - \tilde{\mathbf{x}})^T \mathbf{M} (\mathbf{x} - \tilde{\mathbf{x}}) + \Delta t^2 \left( E_{\text{membrane}}(\mathbf{x}) + E_{\text{bend}}(\mathbf{x}) + E_{\text{contact}}(\mathbf{x}) \right)$$

At each solver iteration $k$:
1. **Compute exact energy gradient** $\mathbf{g}_k = \nabla_{\mathbf{x}} E(\mathbf{x}_k) \in \mathbb{R}^{N \times 3}$ (pure local physics: inertia + triangle StVK/Baraff-Witkin stretch + dihedral hinge bending + external forces + soft collider penalties).
2. **Build 9-channel per-vertex input feature** $\mathbf{f}_i \in \mathbb{R}^9$: current gradient $\mathbf{g}_{k,i}$, previous gradient $\mathbf{g}_{k-1,i}$, and previous update $\Delta \mathbf{x}_{k-1,i}$ (normalized/conditioned per the checkpoint's exact math spec).
3. **Run NeDO GNN forward pass (~113,574 float32 params):**
   - Input projection `9 → 96`
   - `MeanGraphBlock` (depth = 1, hidden width = 96): 1-ring neighbor mean aggregation over CSR vertex adjacency + `LayerNorm` + activation + residual MLP
   - Dual output heads: **direction head** (`tanh`, 3D) × **scale head** (scalar step magnitude) → $\Delta \mathbf{x}_{k,i}$
4. **Update & Interleave Collision / Truncation:**
   - $\mathbf{x}_{k+1} = \mathbf{x}_k + \Delta \mathbf{x}_k$
   - Apply hard body-capsule constraints, pin masks (`invMass == 0`), floor/env planes, and optional self-collision / penetration truncation (e.g., Divide-and-Truncate / DAT or our multi-workgroup `ClothSelfCollideTriCS`).

### Reported Performance Benchmarks
- **Single NeDO GNN iteration:** ~0.37 ms (vs ~2.43 ms for VBD on equivalent setup).
- **Convergence:** 2 orders of magnitude lower residual than VBD and 4 orders lower than Newton in the same wall-clock budget.
- **Throughput:** 65+ FPS on a 2-layer 45K-triangle garment on an RTX 4090 (including zero-intersection truncation).
- **Training cost (if we ever train custom CS weights):** ~49–98 minutes unsupervised on 1 GPU (15 single-layer garments × 56 motion sequences, zero teacher solver).

---

## 4. Mapping Onto Skyrim CS `ClothSimulation`

Roughly **80% of the required infrastructure already exists** in `build/wt-cloth`:

| Component | Existing CS Infrastructure | NeDO Addition Needed |
|---|---|---|
| Skinning, root inertia, wind, water, blasts, wetness | `ClothSimulation.cpp`, `ClothCommon.hlsli` | Reuse as-is to compute $\tilde{\mathbf{x}}$ (predicted inertial position) |
| Welded topology & 1-ring adjacency | `ClothTopology.cpp` (`weldedAdj`, `clothTriangles`) | Upload 1-ring CSR vertex-neighbor list (`VertexAdjOffset/Count` + `FlatVertexNeighbors`) + rest triangle inverse-Dm (`2×2` material space frame) + hinge edge quadruples `(v0, v1, opp0, opp1, restAngle)` |
| Inner solver | `ClothSimulateFusedCS.hlsl` (XPBD, `<= 1024` particles) | Add optional **NeDO Multi-Workgroup Solver** (`ClothNeDOGradCS.hlsl` + `ClothNeDOStepCS.hlsl`) for hero/high-res meshes (1K–15K active verts) |
| Body, gear, Havok env & self-collision | `ClothColliderRig.cpp`, `ClothSelfCollideTriCS.hlsl` | Interleave body-capsule projection / barrier gradient + `ClothSelfCollideTriCS` between NeDO iterations |
| Normals, tangents, motion vectors, VS override | `ClothFinalizeCS.hlsl`, `ClothVS.hlsli` | Reuse unchanged! (Direct 1:1 `Particles` → `FinalizeCS` already supported!) |
| Offline testing & diagnostics | `tools/cloth-workbench` (`ClothWorkbench.exe`) | Prototype & numerically validate NeDO HLSL against `felidai-studio/nedo-clean-v1` golden vectors + A/B compare against XPBD on Buckingham, Malenia's Cape/Dress, and Raiden's Dress |

### Recommended Role in the Engine (Hybrid Solver Strategy)
Do **not** delete our fused-LDS XPBD solver:
- **Background NPCs / Standard Proxy Mode (`<= 640` sim particles):** Keep `ClothSimulateFusedCS.hlsl` (~140–250 µs/cloth, 1 dispatch, unbeatable for crowds).
- **Hero / High-Res Solver Mode (Player & Selected Meshes, 1K–15K verts direct without proxy decimation):** Dispatch **NeDO (`ClothNeDOGradCS` + `ClothNeDOStepCS`)** for 3–8 iterations/frame (~0.5–1.5 ms on modern GPUs) to get cinematic folds, minimal crumpling, and zero proxy upsampling artifacts.

---

## 5. Key Engineering Pitfalls & Mitigation Checklist

1. **Degenerate Skyrim Mod Triangles (NaN Prevention):**  
   Modded NIFs frequently contain zero-area sliver triangles, duplicate vertices, and non-manifold T-junctions. Clamp rest triangle area (`area >= 1e-4`), clamp deformation gradient singular values / StVK strain energy gradients, and sanitize `isnan`/`isinf` before feeding the 9-channel input to `MeanGraphBlock`.
2. **Coordinate Scale Mismatch (Meters vs. Skyrim Units):**  
   NeDO checkpoints are trained in **meters** (`1 m ≈ 70 Skyrim units`, `g = -9.81 m/s²` vs `-686.7 u/s²`). Convert positions/gradients by `kSkyrimToMeters = 1.0 / 70.0` (or scale material moduli & time step consistently) at the gradient boundary so the network sees the exact gradient magnitudes it was trained on!
3. **Numerical Parity Verification First:**  
   Before testing on Skyrim NIFs, write a unit check inside `ClothWorkbench.exe` that feeds the exact golden input tensors from `felidai-studio/nedo-clean-v1` (or exported from `zhojyu/nedo`) into `ClothNeDOStepCS.hlsl` and asserts `maxAbsErr < 1e-4`.
4. **Collision Bottleneck:**  
   NeDO accelerates elasticity, not geometric collision detection. Keep collision handling lean: analytical tapered capsules + soft barrier gradient during NeDO iterations, followed by our tiled `ClothSelfCollideTriCS` (or lightweight DAT truncation only on hero cloth) rather than heavy full-mesh BVH CCD on every iteration.
5. **Licensing Before Public Release:**  
   - Prototyping: OK to test with upstream `zhojyu/nedo` weights and/or `felidai-studio/nedo-clean-v1`.
   - Public CS release (GPL-3.0): Ship either `felidai-studio/nedo-clean-v1` (verify its exact license file at integration time) or our own clean weights trained in ~50 min on open/procedural motions.

---

## 6. Suggested Phased Implementation Plan (for Main Agent)

1. **Phase 0 — Survey & Reference Audit:** Inspect `zhojyu/nedo`, `wrong-nebula/tinyNeDO` (or `scottstts/NeDO-Web-Sim`), and `felidai-studio/nedo-clean-v1` to lock down exact layer dimensions, normalization formulas, weight binary layout, and energy formulations (StVK/Baraff-Witkin + discrete shells bending).
2. **Phase 1 — Workbench Prototype + Golden-Vector Verification:** Implement `ClothNeDOGradCS.hlsl` and `ClothNeDOStepCS.hlsl` in `ClothWorkbench.exe`, verify HLSL forward-pass parity against golden vectors, and benchmark XPBD vs. NeDO on `Buckingham` (`10_dress`, both 640-proxy and full 5,425-active-vert direct!), `Malenia's Cape`, `Malenia's Dress`, and `Raiden's Dress` across `walk`, `turn180`, `sit`, and `wind`.
3. **Phase 2 — Engine Integration (`CommunityShaders.dll`):** Add `SolverType` (`XPBD Fused` vs `NeDO Hero`) per-mesh/global option in `ClothMeshConfig` & `ClothSimulation`, load the single shared `Data/ClothSimulation/Models/nedo_weights.bin` once in `SetupResources()`, profile with CS's GPU profiler, and verify live in Skyrim SE.
