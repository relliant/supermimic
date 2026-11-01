# BrainCo Revo2 hands in the deployment visualization

The standalone MuJoCo policy runner (`deployment.sim2sim`) and the read-only robot
twin (`deployment.twin`) can draw BrainCo Revo2 hands instead of the molded rubber
hands that ship with the Unitree description.

This is a **display change only**. It exists so the picture matches the hardware
that carries the hands, without touching the trained policy or the simulated
physics that the policy is being checked in.

## What changes and what does not

| Item | Revo2 visuals on | Revo2 visuals off |
| --- | --- | --- |
| Hand geometry drawn | Revo2, welded finger pose | Stock molded rubber hand |
| Model mass | 33.341143 kg | 33.341143 kg |
| `nv` / `njnt` / joint order | 35 / 30, unchanged | 35 / 30, unchanged |
| Contacts, gains, armature | unchanged | unchanged |
| Observation/action contract | 99D / 29D, unchanged | same |

The hands are added as **visual-only geometry**: every geom is
`contype=conaffinity=0` with zero density and is parented to the existing
`left/right_wrist_yaw_link` body. The stock rubber-hand geoms are removed so only
one hand is drawn; that body keeps its own inertial, so mass is unaffected.

Consequences worth knowing:

- The fingers cannot move. Their pose is baked into the asset (see below).
- The hands have no collision geometry, exactly like the placeholder they replace.
- Nothing here is used by the controller, the DDS bridge or the exported policy
  bundle. `--mjcf` and `--gains` still point at `data/g1_description/g1_29dof.xml`.
- Hand mass is *not* added to the simulation. Include it only if you deliberately
  want a model that is heavier at the wrist, which would change policy behaviour.

## Selecting it

Both tools take `--visual-hands {revo2,none}`; the default is `revo2`:

```bash
.venv/bin/python -m deployment.sim2sim --policy <ckpt.onnx> ... --visual-hands none
.venv/bin/python -m deployment.twin --interface eth1 --domain <verified> ... --visual-hands none
```

If the asset is missing, the tool prints a warning and draws the rubber hands
instead of failing, so a monitoring page still starts.

## Generating the asset

The merge tool is `tools/attach_revo2_hands.py`. It needs the external
`revo2_description` ROS package (third-party, not vendored) and writes two files:

```bash
.venv/bin/python tools/attach_revo2_hands.py \
  --revo2-dir /path/to/revo2_description \
  --finger-pose open            # or: grasp
```

| Output | Role |
| --- | --- |
| `data/g1_description/g1_29dof_revo2.urdf` | Merged robot description, 29 joints, for inspection |
| `data/g1_description/g1_29dof_revo2_hands.xml` | Hands-only MuJoCo asset that the deployment tools draw |
| `data/g1_description/meshes/revo2_{left,right}_hand/*.STL` | Hand meshes copied from the package |

The merged URDF is not used by the deployment runtime; it is the auditable result
of the merge (mount transform, welded angles, masses). The runtime reads only the
hands-only MJCF, which contains one rigid body per hand at its flange pose with 37
visual geoms in total.

`--finger-pose` selects the welded pose; individual angles can be pinned with
`--set JOINT=RADIANS`, and angles outside the URDF limits are rejected.

### Mounting

The default mounting reuses the G1 wrist flange (`*_hand_palm_joint`,
`0.0415 ±0.003 0` in the `wrist_yaw_link` frame) and rotates each hand so that, in
the flange frame,

| Revo2 axis | Maps to | Meaning |
| --- | --- | --- |
| +Z | flange +X | fingers follow the forearm |
| +X (palm/flexion side) | inward: −Y left, +Y right | palms face the body |
| +Y (thumb side) | −Z left, +Z right | thumb points up |

In URDF roll/pitch/yaw that is `(-π/2, 0, -π/2)` for the left hand and
`(π/2, 0, π/2)` for the right — i.e. `Rx(±90°) · Ry(90°)`, not a single Y
rotation: the roll about the forearm axis is what turns the palm inward instead of
down. The tool asserts this matrix at startup, so an edit to the Euler values
cannot silently roll the hand while still pointing the fingers forward.

This follows the convention of the `robot_data_quality_web` viewer generator
(`scripts/prepare_robot_assets.py` + `tests/test_robot_assets.py`, which asserts
the anatomical matrix independently of any Euler math). Override with
`--mount-rpy` (both hands) or `--left-mount-rpy` / `--right-mount-rpy` /
`--mount-xyz` once a real adapter is measured; overrides are applied verbatim and
are not checked against the anatomical matrix.

The tool verifies itself: the merged URDF must compile to exactly 29 hinge joints,
and the hands-only asset must compile to zero joints with only massless,
non-colliding geoms.

## Verification performed

With `ckpt_020000.onnx` on `walk1_subject1`, 2 s, headless, `--no-realtime`:

- joint RMSE, root RMSE and minimum root height are identical with
  `--visual-hands revo2` and `--visual-hands none`
  (`0.1004801524` rad, `0.0164241226` m, `0.7818325102` m), with zero torque clips.
- Model mass stays `33.341143 kg`; `nv`, `njnt`, `nbody`, body inertias and body
  frames are unchanged, and no colliding geom is added.
- All 37 hand meshes land where the independent reference implementation puts
  them: replaying `robot_data_quality_web`'s `hand_profiles.json` mount + joint +
  visual chain and comparing mesh bounding-box corners in the wrist frame agrees
  to `2.0e-9` m.
- An offscreen render with and without the overlay differs only over the hand
  region, and the rubber hand is no longer visible.

When re-checking by hand, compare mesh *vertices* or bounding boxes, not
`geom_xpos`: MuJoCo recenters a mesh geom to the mesh centroid at compile time, so
`geom_pos` is not the authored visual origin even when the drawing is correct.

This is a display check, not a hardware qualification: the real mounting adapter
and the actual hand pose have not been measured against the robot.
