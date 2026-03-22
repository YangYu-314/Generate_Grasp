# General Pipeline Notes

## Goal

Build a clean, explicit, and maintainable grasp-generation pipeline centered in `pipeline/`.

The new pipeline should separate:

1. mesh preprocessing
2. OBJ to USD asset building
3. geometry-based grasp sampling
4. analytic scoring, including Ferrari-Canny
5. Isaac Sim validation
6. dataset export and bookkeeping

The design goal is not to extend `GraspDataGen` directly. Instead, we use it as a reference source, keep the pieces that are solid, simplify the pieces that are over-coupled, and rewrite the parts that currently mix responsibilities.

## Proposed Pipeline

### 1. Mesh Preprocess

Input:

- raw `obj`

Output:

- cleaned mesh
- mesh quality report
- stable asset metadata

Responsibilities:

- normalize scale and axis convention
- inspect watertightness
- inspect manifoldness
- detect duplicate vertices and degenerate faces
- detect very thin structures and disconnected components
- optionally repair simple issues

This stage should be purely geometry-focused and should not depend on Isaac Sim.

### 2. USD Build

Input:

- cleaned mesh
- physical configuration
- optional per-part metadata

Output:

- standardized `usd`
- optional visual mesh and collision mesh separation

Responsibilities:

- create the object root prim
- author collision approximation explicitly
- author friction, density, and other physical material properties
- preserve metadata needed later in the pipeline

This stage should not contain grasp-generation logic.

### 3. Geometry Grasp Sampling

Input:

- mesh
- gripper model

Output:

- candidate grasps

Responsibilities:

- sample contact points from the mesh
- estimate local normals
- generate candidate gripper poses
- enforce simple geometric constraints
- run fast local collision checks

This stage should be deterministic enough to debug and fast enough to run without simulation.

### 4. Analytic Scoring

Input:

- candidate grasps

Output:

- scored and ranked candidates

Responsibilities:

- antipodal checks
- force-closure checks
- Ferrari-Canny epsilon quality
- heuristic penalties for edge proximity, thin regions, unstable contact geometry, or bad approach direction

Ferrari-Canny should be used before simulation, not after. Isaac Sim should validate top-ranked candidates rather than search for good candidates.

### 5. Isaac Sim Validation

Input:

- top-K analytic candidates
- object USD
- gripper USD or articulation config

Output:

- success or failure labels
- failure modes
- sim traces if needed

Responsibilities:

- spawn object and gripper
- execute approach, close, lift, and hold
- record contact and motion outcomes
- classify failures such as initial collision, close failure, slip, or unstable lift

This stage should stay as a validator, not a generator.

### 6. Export

Input:

- scored candidates
- sim results
- object and gripper metadata

Output:

- dataset artifacts such as `json`, `npz`, or `yaml`

Responsibilities:

- store both analytic and simulation results
- keep provenance for mesh preprocessing and USD config
- support reruns without losing traceability

## What Is Worth Keeping From GraspDataGen

There is useful material in `GraspDataGen`, but it should be treated as a parts bin, not as the architecture to preserve.

### Worth Reusing With Minimal Changes

1. `mesh_utils.py`

File: `/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspDataGen/scripts/graspgen/mesh_utils.py`

Why it is useful:

- it already shows the minimal mechanics for authoring a mesh into USD
- it supports several PhysX collision approximation modes
- it is relatively self-contained compared to the higher-level scripts

Why it still needs cleanup:

- it mixes USD creation with some simulation assumptions
- the API is broader than the first version of our pipeline likely needs

Assessment:

- high reuse value for low-level USD writing
- low reuse value for overall architecture

### Worth Reusing After Simplification

2. `usd_to_obj_converter.py`

File: `/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspDataGen/scripts/graspgen/usd_to_obj_converter.py`

Why it is useful:

- useful as a reference for stage traversal and mesh extraction
- can inform debug tools and round-trip validation

Why it should be simplified:

- our new primary direction is `obj -> usd -> sim`, so `usd -> obj` should stay a utility, not a core dependency

Assessment:

- medium reuse value as a helper or debug tool

3. `object.py`

File: `/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspDataGen/scripts/graspgen/object.py`

Why it is useful:

- it captures the main object-level knobs clearly: `object_scale`, `obj2usd_use_existing_usd`, `obj2usd_collision_approximation`, `obj2usd_friction`

Why it should be simplified:

- these parameters should become plain config structures in the new pipeline
- the argument plumbing is tied to the old application flow

Assessment:

- medium reuse value for config semantics
- low reuse value for code shape

4. `convert_assets.py`

File: `/cluster/home/yangyu1/Isaac/Generate_Grasp/convert_assets.py`

Why it is useful:

- it is closer to the new desired philosophy than much of `GraspDataGen`
- it already separates metadata reading, part loading, scale computation, OBJ merge, and USD writing
- it handles per-part material and density metadata

Why it should be simplified or corrected:

- it still assumes the dataset layout too strongly
- it does not include a proper mesh quality gate before USD authoring
- it bundles preprocessing and exporting together more tightly than ideal

Assessment:

- high reuse value as a local reference for offline asset conversion

## What Should Mostly Be Rewritten

1. `grasp_sim.py`

File: `/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspDataGen/scripts/graspgen/grasp_sim.py`

Why it should mostly be rewritten:

- it entangles object conversion, caching, scene building, and validation
- it lets runtime behavior implicitly create or reuse USD assets
- it is too broad for a clean validator module

Assessment:

- reuse scene construction ideas
- rewrite control flow

2. `grasp_guess.py`

File: `/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspDataGen/scripts/graspgen/grasp_guess.py`

Why it should mostly be rewritten:

- candidate generation is deeply tied to the old data flow
- it does not reflect the cleaner analytic-first architecture we want
- Ferrari-Canny insertion would be easier in a new dedicated scoring stage

Assessment:

- reuse concepts
- rewrite the implementation flow

## High-Level Reuse Summary

Practical estimate:

- keep almost directly: around 20 to 30 percent
- simplify and adapt: around 20 to 30 percent
- rewrite: around 40 to 60 percent

The most reusable layer is the low-level mesh and USD handling.
The least reusable layer is the current orchestration logic.

## Engineering Principles For The New Pipeline

1. No implicit `obj -> usd` conversion inside simulation code.
2. No silent cache reuse unless mesh hash and config hash match.
3. Keep visual mesh, collision mesh, and sampling mesh logically separate.
4. Make each stage runnable on its own.
5. Keep Isaac Sim as a validator, not as the primary search engine.
6. Always preserve provenance: source mesh, repair decisions, collision mode, and scoring version.

## Immediate Next Steps

1. Create the `pipeline/` package structure and define stage boundaries in code.
2. Implement a mesh audit module before any USD writing.
3. Extract or rewrite the minimal USD writer based on `mesh_utils.py` and `convert_assets.py`.
4. Define the candidate grasp data structure that analytic scoring and simulation both consume.
5. Add Ferrari-Canny as the first analytic scoring module before Isaac validation.

## Rough Size Estimate

Current reference size in the existing codebase:

- `grasp_sim.py`: about 1270 lines
- `grasp_guess.py`: about 1179 lines
- `mesh_utils.py`: about 265 lines
- `object.py`: about 138 lines
- `usd_tools.py`: about 276 lines
- `usd_to_obj_converter.py`: about 380 lines
- `convert_assets.py`: about 616 lines

The heavy part is not the low-level tooling. The heavy part is the orchestration and the fact that generation, conversion, caching, and simulation are mixed together.

### Estimated New Code Size If We Build A Clean Pipeline

Reasonable first-pass estimate:

- mesh preprocess and audit: 200 to 400 lines
- USD build layer: 200 to 350 lines
- candidate sampling: 300 to 600 lines
- analytic scoring including Ferrari-Canny integration: 250 to 500 lines
- Isaac validation wrapper: 250 to 500 lines
- shared data structures and config: 150 to 300 lines

Expected MVP total:

- around 1350 to 2650 lines

Expected production-quality total after cleanup, logging, and export polish:

- around 2000 to 3500 lines

This means a full clean rewrite is not tiny. It is feasible, but it is large enough that we should avoid rewriting stable low-level utilities just for the sake of purity.

## Practical Decision

If the goal is to move quickly while reducing overlap risk and improving clarity, the best path is:

1. write a new orchestration layer in `pipeline/`
2. reuse or adapt low-level mesh and USD helpers
3. keep Isaac scene setup ideas, but do not inherit the old control flow

### Recommended Reuse Strategy

Reuse almost directly:

- low-level USD authoring concepts from `mesh_utils.py`
- useful geometry and transform utilities from `usd_tools.py`
- offline asset conversion ideas from `convert_assets.py`

Adapt and simplify:

- object config semantics from `object.py`
- any USD extraction utility that is still useful for debugging

Avoid carrying over as-is:

- `grasp_guess.py`
- `grasp_sim.py`

## Recommendation Threshold

Use the old implementation directly if:

- the main priority is short-term delivery
- analytical scoring only needs to be inserted with minimal architectural cleanup
- we are comfortable carrying forward current coupling and technical debt

Build the new `pipeline/` orchestration if:

- Ferrari-Canny and future analytical stages are first-class citizens
- we want each stage to be independently runnable
- we want lower long-term maintenance cost
- we care about making the code clearly distinct from the current `GraspDataGen` control flow

My recommendation:

- do not fully rewrite from scratch
- do not continue extending the old top-level scripts
- build a new pipeline and selectively migrate the stable lower-level pieces
