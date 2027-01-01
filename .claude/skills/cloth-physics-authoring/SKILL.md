---
name: cloth-physics-authoring
description: End-to-end guide for adding, converting, authoring, diagnosing, and tuning GPU XPBD cloth and hair physics using Community Shaders Cloth Simulation and ClothWorkbench.exe. Covers automatic HDT-SMP conversion, vanilla/non-SMP pin-bone setup, RGBA UV weight-map authoring, offline D3D11 simulation/diagnostics/GIF previews, interactive 3D viewport tuning, anti-crumple XPBD material calibration, and packaging for mod release.
---

# Cloth Physics Authoring & Conversion (Community Shaders)

This skill covers the complete workflow for adding or converting cloth/hair physics on Skyrim SE/AE equipment using **Community Shaders Cloth Simulation** and the standalone offline tool **`ClothWorkbench.exe`** (which compiles and runs the exact same HLSL compute shaders as the game DLL, ~160–300 µs/frame with zero game launch needed).

---

## 1. Choose the Right Conversion Path

| Outfit Type | Recommended Path | Assets Needed |
|---|---|---|
| **HDT-SMP outfit** (`.xml` linked via `NiStringExtraData`) | **Path A: Automatic SMP Takeover** | None (automatic runtime import + disk cache + FSMP handoff). Fine-tune in-game via `Scene Cloths` or override JSON. |
| **Vanilla / Non-SMP mesh** (cape, skirt, robe, hair) | **Path B: Pin-Bones / Top-Z Rule** | In-game `Show Non-Physics Meshes` picker (writes `MeshOverrides.json`), OR a small `Equipment/*.json` rule with `pinBones`. |
| **Complex / Multi-Layer / High-Craft Dress** (e.g. ruffled gowns, split panels, stiff waist + fluid hem) | **Path C: Authored UV Weight Map + Offline Tuning** | `ClothWorkbench.exe` + `author_weight_map.py` → 1024×1024 RGBA UV mask PNG + `Equipment/*.json` rule. |

### Path A — Automatic HDT-SMP Conversion
1. Ensure **Runtime Import HDT-SMP Cloths** and **Disable FSMP CPU Physics on Takeover** are enabled in the CS Menu under *Cloth Simulation*.
2. Equip the outfit in-game. The plugin parses the XML's dynamic bones (`mass > 0`), writes a JSON cache under `Data/ClothSimulation/Cache/SMP/` (`cacheVersion = 3`), and pauses hdtSMP64 CPU simulation on those bones so nothing double-simulates.
3. For split multi-shape outfits (e.g. 6 separate skirt panels sharing the same `.xml`), keep **Merge Split Equipment Parts** enabled — sibling shapes sharing the same parent node, root bone, XML/NIF, and overlapping AABBs (`6.0u` pad) automatically weld into one continuous simulation (`[xN]` badge in `Scene Cloths`).
4. Material/preset edits on any merged sibling automatically sync across the group; uncheck **Allow Sibling Merge** in the floating editor to split one shape out independently.

### Path B — Vanilla / Non-SMP Meshes
1. **In-game quick setup:** Open *Cloth Simulation → Per-Mesh Configuration → Scene Cloths*, enable **Show Non-Physics Meshes** (optionally **Hide Body Parts**), click the mesh's dropdown → **Enable (Pin Bones)...** or **Enable (Top-Z Pin)...**, apply the **Cape / Cloak** or **Skirt / Robe** bone preset (or check exact bones), and tune live. Changes save to `Data/SKSE/Plugins/CommunityShaders/ClothSimulation/MeshOverrides.json`.
2. **Modder JSON rule:** Create `Data/ClothSimulation/Equipment/<ModName>.json`:
   ```json
   {
     "equipment": [
       {
         "name": "My Mod - Nightingale Cape",
         "enabled": true,
         "matchShapeName": ["Cape"],
         "excludeShapeName": ["Body"],
         "material": "wool_cape",
         "pinMode": "pin_bones",
         "pinBones": ["NPC Head [Head]", "NPC L Clavicle [LClv]", "NPC R Clavicle [RClv]", "NPC Spine2 [Spn2]"],
         "pinBoneThreshold": 0.20,
         "requireClothBones": false,
         "doubleShellCoupling": true
       }
     ]
   }
   ```
   - Set `"requireClothBones": true` when a single `BSTriShape` contains *both* rigid armor (torso/legs) and cloth (cape), so flood-fill expands outward only from cloth-bone seeds up to the `pinBones` barrier.

---

## 2. Offline Authoring & Verification Workflow (`ClothWorkbench.exe`)

Location:
- Sources: `tools/cloth-workbench/` (`NifReader.h`, `ClothCookerOffline.h`, `ClothDiagnostics.h`, `InteractiveViewport.h`, `main.cpp`, `author_weight_map.py`, `pack_gif.py`, `build.ps1`)
- Build command: `powershell -ExecutionPolicy Bypass -File tools/cloth-workbench/build.ps1` → `build/cloth-workbench/ClothWorkbench.exe`

### Step 1 — Inspect Geometry, Shells, UVs & Static Lints
```powershell
ClothWorkbench.exe inspect `
  --nif "path\to\Outfit_1.nif" `
  --xml "path\to\Outfit.xml" `
  --shape "10_dress" `
  --skeleton "path\to\skeleton_female.nif" `
  --mask "path\to\mask.png" `
  --out-json inspect.json `
  --out-verts verts.csv `
  --out-uv-atlas uv.png `
  --out-views views.png
```
Always check:
- **Shell layout & UV overlap:** Verify `uvOverlapPct` on each shell. Stacked/mirrored UVs can't carry distinct weights per shell via UV alone (prefer `mask_and_bones` or `pin_bones`).
- **UV axis orientation:** Never assume `V` is vertical! Check `corr(u, z)` vs `corr(v, z)` on `verts.csv` (many Skyrim skirts pack waist-to-hem along **`U`**, rotated 90°!).
- **Static lints:**
  - `maskLint.uvBleedVerts` → increase mask island dilation padding.
  - `maskLint.steepMaskEdges` → feather `R` across 2–3 edge rings below the waist seam.
  - `maskLint.orphanFreeClusters` → every free island needs at least one pinned anchor vertex.
  - `bindPosePenetration` → check which capsules already overlap rest geometry before tuning.

### Step 2 — Author the RGBA UV Weight Map
**Channel contract** (`UvMaskTexture::Sample`, top-down image rows `v = 0` top → `v = 1` bottom, bilinear wrapped):

| Channel | Name | Meaning | Authoring Guidance |
|---|---|---|---|
| **R** | `Free / MaxDist` | `0` = pinned rigid, `> 0` = free cloth max-distance multiplier | `0.0` on bodice/waist/straps; ramp smoothly over 2–3 rings below seam. On layered dresses, keep the *inner* skirt tighter underneath the *outer* tier. |
| **G** | `Backstop` | `0` = tight against body, `1` = full inward/backward freedom | Low (`0.15–0.45`) near hips/butt, high (`0.85–1.0`) near hem. Use `backstopStrength = 0.0` if hips pull flat. |
| **B** | `Stiffness` | `0` = fluid/soft, `0.5` = neutral, `1` = structured/stiff | High (`0.90–0.96`) at pleated waistbands/belts; moderate (`0.40–0.65`) at ruffled hems. |
| **A** | `Wind` | `0` = immune, `1` = full wind response | Low (`0.03–0.10`) at waist, higher (`0.60–0.95`) at hem. Shield inner layers slightly below outer layers. |

Always apply **6–10 px outward island dilation** after painting so bilinear sampling never pulls black `(0,0,0,0)` across UV seams. You can use `tools/cloth-workbench/author_weight_map.py` as a clean Python + NumPy template (no Pillow needed).

### Step 3 — Run Headless Diagnostics & Anti-Crumple Checks
```powershell
ClothWorkbench.exe simulate `
  --nif "path\to\Outfit_1.nif" --shape "10_dress" --skeleton "path\to\skeleton_female.nif" `
  --xml "path\to\Outfit.xml" --mask "path\to\mask.png" --pin-mode mask --layer-mode auto `
  --body-shape "3BA" --rigid-shapes "10_dress_neck,10_dress_sash,10_dress_strap" `
  --material "path\to\material.json" --substeps 6 --proxy-target 640 `
  --scenario idle,walk,run,sprint_spin180,sit,crouch --frames 90 `
  --views front,quarter,crumple,heatmap `
  --metrics metrics.json --render render.png `
  --out-diag-uv diag_uv.png --out-diag-uv-preview diag_uv_preview.png
```
Optional in-game interaction flags:
- `--wind-speed <u/s>` / `--wind-dir <deg|rotating>` / `--wind-gust <0..1>`
- `--water-z <z>` (buoyancy + fluid drag + water plane visual)
- `--wetness <0..1>` (rain/water modulation: heavier, more damped, less wind, softer bend)
- `--blast-frame <f>` / `--blast-strength <s>` / `--blast-dir <x,y,z>` (`0,0,0` for radial explosion)
- `--seat-z <z>` / `--wall-y <y>` (analytical `EnvPlanes`)

### Step 4 — Inspect Visually in the Interactive 3D Viewport
```powershell
ClothWorkbench.exe view `
  --nif "path\to\Outfit_1.nif" --shape "10_dress" --skeleton "path\to\skeleton_female.nif" `
  --xml "path\to\Outfit.xml" --mask "path\to\mask.png" --pin-mode mask --layer-mode auto `
  --body-shape "3BA" --rigid-shapes "10_dress_neck,10_dress_sash,10_dress_strap" `
  --material "path\to\material.json" --scenario walk --color-mode outfit
```
- **Camera:** Left-drag = orbit, Right/Middle-drag = pan, Wheel = zoom, `R` = reset.
- **Top bar:** View modes (`OUTFIT`, `SHELLS`, `CRUMPLE`, `HEATMAP`, `UV DIAG` side-by-side) + scenarios (`IDLE`, `WIND`, `WALK`, `RUN`, `SPIN180`, `SIT`, `CROUCH`, `SHOWCASE`).
- **Bottom bar / keys:** Play/Pause (`Space`), Step (`.`), Reset (`Bksp`), Colliders (`C`), Body (`B`), Wind (`W`), Water (`T`), Wet (`U`), Blast (`F`), Bend stiffer/softer (`[`/`]`), Petticoat (`-`/`+`), Screenshot (`S`).

### Step 5 — Pack an Animated GIF Preview (Optional)
```powershell
ClothWorkbench.exe simulate ... --scenario showcase --frames 210 --frame-stride 3 `
  --panel-size 360 --views front,quarter,side --color-mode outfit --show-colliders 0 `
  --dump-raw showcase.bin
python tools/cloth-workbench/pack_gif.py --raw showcase.bin --out showcase.gif --fps 20 --dither
```

---

## 3. Physically Active XPBD Material & Layer Reference

With `subDt = (1/60) / 6 = 0.00278s`, `invSubDtSq = 129,600`. Bending constraints only exert meaningful anti-crumple stiffness when **`bendCompliance` is in the `2e-6` to `1e-4` range**! Values `> 0.001` reduce bending to `< 1%` strength per substep and cause heavy solver buckling/crumpling.

| Material | `stretchCompliance` | `bendCompliance` | `damping` | `animDrive` | Notes |
|---|---:|---:|---:|---:|---|
| Armored Tasset | `0.000002` | `0.000002` | `4.5` | `8.5` | Rigid leather/plate panels |
| Heavy Leather | `0.000005` | `0.000004` | `3.6` | `4.2` | Structured belts, coats |
| Gala Satin / Structured Dress | `0.000005` | `0.000005` | `2.5` | `1.6` | Crisp pleats, low crumpling (use petticoat `0.65–0.75`) |
| Heavy Cloak | `0.000006` | `0.000008` | `1.0` | `0.0` | Weighted travel cloaks |
| Wool Cape | `0.000008` | `0.000015` | `0.8–2.0` | `0.0–1.5` | Default balanced cloth |
| Linen | `0.000010` | `0.000030` | `0.7–1.5` | `0.0` | Everyday robes/skirts |
| Hair | `0.000010` | `0.000050` | `1.8` | `2.0` | Soft strand sway |
| Silk / Chiffon | `0.000010` | `0.000090` | `0.5–0.85` | `0.0` | Flowing, delicate layers |

**Multi-layer & support settings:**
- `AutoUnifiedProxy` (default): collapses overlapping/back-lining shells onto one driver cage to eliminate inter-layer clipping.
- `SignedSeparation`: simulates layers separately with shell-consistent one-sided compliant push-out (best when two layers must swing apart independently).
- `petticoatStrength` (`0.5–0.8`) & `petticoatFullness` (`0.88–1.05`): holds A-line/bell dress volume under gravity while auto-squishing when sitting/crouching.

---

## 4. Diagnostics-to-Fix Reference

| Diagnostic Code | Meaning | How to Fix |
|---|---|---|
| `CRUMPLE_SOLVER_BUCKLING` | Sim/proxy mesh edges folding sharply (`simSharpCreasePct` high, `normalRoughnessRatio > 1.5`) | **Lower `bendCompliance`** (e.g. `0.000005–0.00002`), raise `substeps` (`6 → 8`), or raise mask `B` (stiffness) in the affected UV zone. |
| `CRUMPLE_PROXY_AMPLIFICATION` | Render mesh much rougher than coarse proxy cage | Raise `proxyTargetParticles` (`640 → 900`), or inspect `cook.proxyFidelity.maxBindDist`. |
| `CRUMPLE_COLLISION_PINCH` | Triangles crushed where cloth hits a capsule | Lower `colliderRadiusScale` slightly, widen `seamCollisionFade`, or add `petticoatStrength`. |
| `SEAM_KINK` | Sharp angle jump or stretch across pinned/free boundary | Feather mask `R` smoothly over 2–3 rings below the waist/shoulder seam and increase `SeamCollisionFade`. |
| `MASK_STEEP_EDGE` | `|R(v0) - R(v1)| > 0.45` across one edge | Soften mask gradient before baking/exporting. |
| `UV_SEAM_BLEED` | Bilinear sample pulls background `(0,0,0,0)` across UV island edge | Run 6–10 px outward island dilation on the RGBA mask PNG. |
| `ORPHAN_FREE_CLUSTER` | Disconnected free island with zero pinned vertices | Paint `R = 0` on its attachment edge, or switch to `pin_bones`. |
| `BIND_POSE_PENETRATION` | Rest-pose mesh starts inside a body capsule | Adjust collider rig preset or `colliderRadiusScale` / `margin`. |
| `CAPSULE_HOTSPOT` | Repeated penetration into one specific bone capsule | Check that capsule's scale/offset in `HumanoidRigs.json` or increase `petticoatFullness`. |
| `LAYER_CLIP_ZONE` | Outer shell behind inner shell in specific region (e.g. `Front-Mid`) | Prefer `AutoUnifiedProxy`, tighten inner-shell mask `R` under the outer tier, or increase `petticoatStrength`. |
| `JITTER_OSCILLATION` | High-frequency velocity sign flips (`>= 12 Hz`) | Raise `damping` slightly, leave experimental `Opposite-Side Trap Unwind` / `Torso Anti-Tunneling` OFF unless needed, check `constraintFightVerts`. |
| `SILHOUETTE_DEFLATED` | Hem radius collapsed relative to bind pose | Raise `petticoatStrength`/`petticoatFullness` or lower `gravityScale`. |

---

## 5. Packaging & Final In-Game Verification

Place user-distributable files under the mod's `Data/` folder:
```text
Data/ClothSimulation/
  Equipment/<YourOutfit>.json
  Materials/<YourMaterial>.json       (optional, if custom preset)
  Masks/<YourOutfit>_mask.png         (relative path in rule: "ClothSimulation/Masks/...")
  Colliders/<YourRig>.json            (optional, if custom body rig)
```
Then load Skyrim SE once to confirm:
1. `CommunityShaders.log` shows `Cooked '<shape>'` with zero `[E]` shader/JSON errors and clean FSMP handoff (`Disabled FSMP CPU physics`).
2. Final visual lighting, real animations, and camera framing match the offline `ClothWorkbench` preview.
