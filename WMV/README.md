# WMV

Semantic–Trace World Verifier for self-improving world models.

> Repository rule: every code change must update this README so that the
> current implementation status, ordered workflow, and runnable commands stay
> synchronized with the code.

Current revision: selector-independent four-stage workflow with Manual/DINO
keypoint selection, reference-frame 3D trace construction, trace-WM training
sample preparation/MolmoMotion adapter, and trace verification/action-expert
interfaces.

## Design invariant

Keypoint selection is replaceable and cannot leak into later stages:

```text
Manual clicks | DINOv2 | SAM mask | simulator surface points
                            ↓
                    list[Keypoint]
                            ↓
              tracker + depth/pose lifting
                            ↓
                      TraceBundle [P,T,3]
                            ↓
          trace world model / verifier / Action Expert
```

The tracker, trace world model, verifier, and Action Expert never inspect
whether a point came from a human, DINO, SAM, or a simulator.

## Installation

Local:

```bash
cd "/Users/zhoujinxian/Documents/Self-improving World Model/WMV"
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pytest -q
```

Install the optional DINOv2 path:

```bash
pip install -e '.[dino]'
```

Server:

```bash
ssh 32196
cd /root/nano-world-model/WMV
/root/miniconda3/envs/nanowm/bin/pip install -e .
export PATH="/root/miniconda3/envs/nanowm/bin:$PATH"
```

## Ordered workflow

Run the following stages in order. Examples write intermediate artifacts under
`runs/demo/` so the output of each stage is explicit.

### 1. Select keypoints

Output contract: `keypoints.json`, containing only pixel `xy`, `entity_id`, and
`frame_index`. All later commands consume this same format.

#### Option A — manually specified points

Runs `wmv.keypoints.ManualKeypointSelector` through the CLI:

```bash
mkdir -p runs/demo

wmv select-manual \
  --point 120,180 --entity 0 \
  --point 155,182 --entity 0 \
  --point 420,210 --entity 1 \
  --output runs/demo/keypoints.json
```

#### Option B — μ0-style DINOv2 semantic points

Runs `DinoV2PatchEncoder` followed by `SemanticKeypointExtractor`: DINO patch
clustering, temporal entity association over representative frames, coverage
quota, and per-entity farthest-point sampling.

```bash
wmv select-dino \
  --image /path/to/frame_t-2.jpg \
  --image /path/to/frame_t-1.jpg \
  --image /path/to/frame_t0.jpg \
  --model facebook/dinov2-small \
  --device cuda \
  --num-entities 8 \
  --budget 32 \
  --output runs/demo/keypoints.json
```

Changing Option A to B does not change Steps 2–4.

### 2. Track the selected points and construct 3D traces

Runs `wmv.trajectory.lift_pixels_to_camera` and
`camera_tracks_to_reference` through `wmv build-trace`.

The current WMV core does not bundle a heavyweight tracker. Produce
`tracking.npz` with TAPIP3D, AllTracker+ViPE, simulator ground truth, or another
backend. It must contain:

```text
points_uv       float [P,T,2]     tracked pixel coordinates
depth           float [P,T]       metric depth at each tracked point
intrinsics      float [3,3] or [T,3,3]
camera_to_world float [T,4,4]
visible         bool  [P,T]       optional; defaults to all visible
```

Then construct a camera-motion-invariant reference-frame trace:

```bash
wmv build-trace \
  --keypoints runs/demo/keypoints.json \
  --tracking-npz /path/to/tracking.npz \
  --reference-index 0 \
  --caption "push the T block to the target" \
  --output runs/demo/trace.npz
```

Output `trace.npz` stores `xyz [P,T,3]`, visibility, entity ids, original query
pixels, and caption. μ0/VGGT+TAPIP3D and MolmoMotion/AllTracker+ViPE should both
terminate at this same contract.

### 3. Train or run the trace-based world model

#### 3A — prepare a selector-independent training example in WMV

Runs `wmv.interfaces.TraceTrainingExample` serialization:

```bash
wmv prepare-training \
  --trace runs/demo/trace.npz \
  --history-steps 3 \
  --instruction "push the T block to the target" \
  --output runs/demo/trace_training_sample.npz
```

The output contains `history_xyz [P,H,3]`, `future_xyz [P,F,3]`, visibility,
keypoint pixels, entity ids, and instruction. Selector provenance is absent.

#### 3B — run a released MolmoMotion trace world model

On server `32196`, the official example consumes known 2D points and 3D
history and returns `future_3d [P,F,3]`:

```bash
ssh 32196
cd /root/molmo-motion
/root/miniconda3/envs/molmo-motion/bin/python examples/01_quickstart.py \
  --model allenai/MolmoMotion-4B-H3-F30
```

No-GPU interface check using its bundled prediction:

```bash
/root/miniconda3/envs/molmo-motion/bin/python examples/01_quickstart.py \
  --from-prediction
```

WMV's lazy wrapper is `wmv.molmo_motion_adapter.MolmoMotionAdapter`.

#### 3C — train/fine-tune MolmoMotion on trace supervision

This is an external training backend, not reimplemented by WMV:

```bash
ssh 32196
cd /root/molmo-motion

/root/miniconda3/envs/molmo-motion/bin/torchrun --nproc-per-node=8 \
  launch_scripts/sft.py \
  /path/to/Molmo2-4B-Pretrain \
  trajectory_3d_human_p8_h3_f8 \
  --save_folder=/path/to/checkpoints/MolmoMotion-WMV-stage1
```

The AR model trains future coordinate answer tokens with CE. The paper's FM
variant instead trains a continuous trajectory DiT with future-only
flow-matching MSE; the public repository currently focuses on the AR variant.

### 4. Verify traces and train/use the Action Expert

#### 4A — trace verifier

Compare a target/subgoal trace with a predicted NanoWM/MolmoMotion trace. This
runs `trace_motion_features` and returns a score suitable for compositional
verification:

```bash
wmv score-traces \
  --target runs/demo/target_trace.npz \
  --prediction runs/demo/predicted_trace.npz \
  --scale 0.10
```

For action reachability, instantiate
`wmv.verifier.TraceReachabilityVerifier(h)` where the sparse inverse model
`h(trace_start, trace_goal) -> action_chunk`; combine it with SWM predicates via
`CompositeVerifier`.

#### 4B — connect verifier score to NanoWM CEM

`wmv.nanowm_adapter.make_cem_objective` converts higher-is-better verifier
scores into NanoWM's lower-is-better loss:

```python
from wmv.nanowm_adapter import make_cem_objective

objective_fn = make_cem_objective(score_candidates)  # loss = 1 - score
# Pass objective_fn to nano-world-model/src/planning/cem_planner.py::CEMPlanner
```

NanoWM training/rollout still runs from its own root:

```bash
ssh 32196
cd /root/nano-world-model
/root/miniconda3/envs/nanowm/bin/python src/main.py \
  experiment=dino_wm_pusht dataset=dino_wm/pusht model=nanowm_b2
```

#### 4C — train the MolmoMotion-initialized Action Expert

MolmoMotion's robotics recipe initializes a MolmoBot backbone from motion
pretraining and trains a flow-matching ActionExpert. Configure checkpoint/data
paths in its YAML, then run:

```bash
ssh 32196
cd /root/molmo-motion/robotics
export MOLMOBOT_REPO=/path/to/patched/MolmoBot

bash launch_scripts/train.sh configs/molmobot_pickplace.yaml
```

This is the implicit-transfer route. The explicit WMV route instead feeds
`TraceBundle` or trace-denoising features into an Action Expert and retains the
trace as a separately inspectable verifier signal.

## What is implemented versus external

Implemented in WMV:

- Manual and DINOv2 keypoint selectors with one output contract;
- reference-camera 3D lifting from tracked pixels/depth/poses;
- trace training-example schema and MolmoMotion inference adapter;
- trace motion features, sparse inverse consistency, semantic predicates,
  conservative composition/abstention, and NanoWM CEM adapter;
- modular `KeypointSelector`, `TraceExtractor`, `TraceWorldModel`, and
  `ActionExpert` protocols.

External backends currently required:

- 2D/3D tracking: TAPIP3D, AllTracker, simulator state, etc.;
- long-video global reconstruction: VGGT or ViPE;
- large trace-WM training: MolmoMotion/μ0 implementation;
- robot Action Expert training: patched MolmoBot or a future WMV-native head.

WMV does not claim a full μ0 reproduction. See
`RESEARCH_NOTES.zh-CN.md` for the detailed method analysis and experiment plan.
