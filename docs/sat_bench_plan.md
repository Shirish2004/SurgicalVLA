# SAT-Bench — Surgical Assistance Task benchmark and environment: plan v0.2

Working name; check for name collisions before release: "SAT" is already used by the Spatial Aptitude
Training dataset for VLMs, and the video-text set "SATA" in SurgWorld is similar. Alternatives:
*ScrubBench*, *ORAssist-Bench*, *SterileBench*. Status: **plan only (2026-12-14). Nothing here is
built or measured.** Anything marked *verify* must be closed before it is relied on.

Companion: `docs/sota_plan.md` (v3) holds the model (SurgicalVLA-K) and the external benchmarks.

**Changes in v0.2 (2026-12-14)**

1. **Model first.** The benchmark is built after SurgicalVLA-K has passed Gate M4 (SurgVLA-Bench)
   in `sota_plan.md`. Only the feasibility spike (Gate B0) and the hand-proxy prototype may run
   earlier, and only when the GPU is idle.
2. **Hardware corrected:** one RTX A4500 (20 GiB), governed at 85% rolling mean / 90% ceiling; not
   14.4 GiB.
3. **Backend choice is measured, not assumed:** Gate B0 compares Isaac Lab-Arena with ManiSkill3
   (SAPIEN, Apache-2.0, GPU-parallel rendering, ships mobile manipulators and a Unitree G1). The task
   spec stays backend-agnostic (§3.1).
4. **External anchors for the handover track:** HandoverSim (human→robot) and R2HandoverSim
   (robot→human, IROS 2026) already define handover success and five handover-quality metrics. SAT-Bench
   adopts those metrics and adds instrument-specific safety (§7), and validates its hand proxy against
   them (§6).
5. **MANO and DexYCB are non-commercial (verify).** The released benchmark uses its own hand proxy;
   MANO-based tasks stay an optional research-only add-on.
6. **More tasks** (§5.2, marked *new*), ranked by publishability in §5.3.
7. Baselines include SurgicalVLA-K with its own flags off and on, so the benchmark tests the model's
   claims (target prediction, relation grounding, safety filter) rather than only success.
8. Instrument assets should match SurgicalSAM's EndoVis classes where possible (needle driver,
   forceps, scissors, clip applier), so the model's segmenter transfers; add per-asset class ids to
   the asset manifest.

Scope in one line: a **unified, extensible simulation benchmark for assistive tasks around surgery**
— instrument handover, mobile manipulation in the operating room, bench-top assistance — with
tasks, environments and robots that the community can add. **No patient contact and no surgery:**
tissue manipulation, suturing and dissection are covered by SurgVLA-Bench, ORBIT-Surgical and
SutureBot, and are out of scope here.

---

## 0. Verdict in one page

1. **There is a real gap, but it is narrower than "a surgical-assistance benchmark".** Published
   simulators and benchmarks already cover laparoscopic tasks (SurgVLA-Bench, ORBIT-Surgical, SurRoL),
   hospital digital twins and reference workflows (NVIDIA Isaac for Healthcare / Rheo), and hospital
   chores for VLM agents (HospitalBench). What none of them offers is a **policy-level (VLA) benchmark
   for instrument handover to a simulated human hand and OR mobile manipulation, across several
   embodiments, with precision and safety metrics as first-class outputs** (§1).

2. **Do not build a simulator; compose on Isaac Lab-Arena.** Arena already separates Scene,
   Embodiment and Task, builds environments at runtime, chains sequential tasks, runs parallel
   evaluation and a policy client–server, and the Isaac for Healthcare repository already ships healthcare
   Arena environments and embodiments (dVRK, STAR, SO-ARM101, Unitree G1). Your requirements —
   environment creation, task creation, adding robots, a unified framework — map one-to-one onto those
   primitives (§3). The decision is gated by a feasibility spike on the single 20 GiB GPU (Gate B0), which also
   measures ManiSkill3 as the lighter alternative.

3. **Ship small, then grow.** v0.1 = 8 tasks, 2 embodiments (Piper fixed arm, Scout Mini + Piper),
   the handover track first. v1.0 ≈ 22 core tasks + optional extras, 4–6 embodiments (§5).

4. **Benchmark hygiene is the contribution a reviewer will check.** Every task needs a scripted
   oracle that proves solvability from the policy's own observations, a null-policy baseline, unit-tested
   success checkers, a human audit of sampled rollouts, pinned versions and licences, and a hidden or
   canary-protected test split (§7, §10). HospitalBench, the nearest competitor, shows what happens
   without them: 15 of 60 planned runs, one run per cell, no baselines, three unconfirmed asset
   licences, and a stated "first results only" scope.

5. **Own-benchmark bias is the main scientific risk.** Mitigation: validate the model on external rungs
   (SurgVLA-Bench, ORBIT-Surgical) as in `sota_plan.md`; give baselines equal tuning budgets; release
   baselines, seeds and logs.

6. **A scientific question that makes this more than a task list:** does *surgical* pretraining
   (GR00T-H-N1.7, trained on Open-H) transfer to OR *assistance* tasks, relative to generic GR00T-N1.7?
   The benchmark is the first place this can be tested. Treat it as a hypothesis, not a result.

---

## 1. Positioning: prior art and the gap

| Work | What it is | Policy type evaluated | Humans in the loop | Handover to a hand | Multi-embodiment | Gap relative to SAT-Bench |
|---|---|---|---|---|---|---|
| **ORBIT-Surgical** (ICRA 2024) | Isaac Sim/Lab simulator, 14 tasks, dVRK + STAR, RL/IL workflows, teleop, sim-to-real for state policies | RL, BC; I found no VLA scores | no | inter-arm needle handover only | 2 surgical platforms | laparoscopic bench tasks; no human receiver, no mobile base, no language benchmark |
| **SurgVLA-Bench** (MICCAI 2026) | SurRoL (PyBullet), 8 laparoscopic tasks in 3 levels, ≈800 demos, 4 VLAs evaluated | VLA | no | no | 1 | rigid-body physics, binding-trigger grasping, no handover or OR logistics |
| **Isaac for Healthcare / Rheo** | reference workflows on Isaac Lab-Arena: surgical envs, G1 surgical-tray pick-place, trocar assembly, case-cart tasks | GR00T-family examples | no (per HospitalBench's reading) | no | several | workflows, not a leaderboard; few tasks; no common metrics |
| **HospitalBench** (arXiv 2611.19274) | 10 hospital chores × 5 dependent sub-tasks, Isaac Sim, Arena, Ridgeback + Franka | **VLM agents calling skills**; no trained VLA | simulated moving staff (people-extension licence needed) | no | 1 | low-level control not measured; first results only |
| IONA (WPI, IROS 2023) | ROS/Unity nursing-robot testbed with mobile-manipulation benchmark tasks | classical / shared autonomy | yes (teleop) | partly | 1 | not VLA-oriented, not Isaac |
| RCareWorld, Assistive Gym | caregiving / daily-living assistance simulation | RL | simulated humans | physical assistance | several | not OR / instrument handling |
| RoboTwin 2.0 handover tasks | generalist bimanual benchmark | VLAs | no | block / microphone between arms | 1 | top models already 98–100% (not discriminating) |
| RoboNurse-VLA, 2026 voice-interactive scrub technician | real-robot systems | VLA | real hand | **yes** | 1 each | no public benchmark, no code-level protocol |

**The white space SAT-Bench occupies:**
1. a **receiver-in-the-loop handover benchmark** for trained policies (not only VLM agents), with a
   simulated hand and instrument-specific safety metrics;
2. **the same task and metrics across embodiments** (fixed arm, mobile manipulator, humanoid), through
   an action-space adapter layer;
3. **OR logistics for VLAs** (fetch tray, sterile-field-aware placement, cart pushing, sharps disposal)
   alongside the handover track;
4. **precision, safety and latency as primary outputs**, not only success;
5. an **open extension contract** (add a robot, task or environment, with automatic conformance
   tests).

What it must not claim: clinical validity, safety certification, or equivalence with real-robot
performance unless a paired real/sim study is run (§12).

---

## 2. Scope and non-goals

In scope: handover of surgical instruments (scalpel, forceps, straight and curved Mayo scissors, needle
driver, clamp, gauze), take-back, tray handling, count and reconcile, sharps disposal, fetch and
carry in an operating room, cart and pole pushing, door and drawer interaction, humanoid carry,
bench-top surgical-assistance primitives without tissue (gauze, needle pick into a tray, FLS-style peg
transfer, camera holding by voice command).

Out of scope: patient or tissue contact; suturing, dissection, retraction, suction on tissue; clinical
decision support; force-controlled medical procedures; any claim about clinical safety.

---

## 3. The unified framework

### 3.1 Build-on decision and fallback

**Primary: extend Isaac Lab-Arena** (open source, Apache-2.0; Scene / Embodiment / Task primitives,
`ArenaEnvBuilder` composing into an Isaac Lab manager-based env, sequential task chaining, relational
object placement, parallel evaluation, policy client–server, LeRobot Environment Hub sharing, an
Isaac for Healthcare workflow layer). Reuse i4h-workflows assets and embodiments where licences allow.

Why not write a new robosuite-style framework: robosuite's concepts (robot, gripper, controller,
arena, task/environment) exist in Arena as Embodiment, Scene and Task, already with GPU-parallel
evaluation and healthcare content; a fresh framework would spend months re-implementing them.

**Why this may fail on your hardware:** Isaac Sim/Lab are GPU-heavy; the benchmarks in the ecosystem
list a recent Isaac Sim 6.x and an Isaac Lab 3.0 (Newton) upgrade; Arena's 0.4 release was a developer
preview at the time of writing (*verify the current tag*). The GPU has 20 GiB and also has to run the
policy during evaluation.

**Measured alternative: ManiSkill3** (SAPIEN; Apache-2.0; GPU-parallel simulation and rendering;
mobile manipulators and a Unitree G1 in the asset set; LeRobot-compatible data export *verify*). It has
no healthcare content, so OR scenes and instruments would be our assets, but it is likely to give
several times the rendered steps/s per GiB. The task spec (§3.6) and metrics are written against a
thin `satbench.core` interface so either backend can host them.

**Gate B0 (1–2 weeks, GPU idle time only): feasibility spike.** On the target GPU, build the same
scene (Piper, tray, one instrument, 2–3 rendered cameras) in Arena and in ManiSkill3; run SurgicalVLA-K
(or SmolVLA if the model is not ready) at control rate; record peak memory, steps/s (1 and N parallel
envs), policy latency, and setup time. Choose the backend with the better steps/s at equal fidelity
unless Arena's healthcare assets save more than the throughput costs. Fallbacks: (1) fewer /
lower-resolution cameras; (2) headless evaluation on a rented GPU; (3) MuJoCo lite backend for the
fixed-arm tracks.

### 3.2 Primitives

| Primitive | Responsibility | Arena mapping | Extension point |
|---|---|---|---|
| **Scene** | OR room, tray table, Mayo stand, sterile field volume, carts, doors, drawers, lighting | Arena Scene (assets + relations) | `scenes/` plugin; asset manifest with licence |
| **Embodiment** | robot, sensors, controllers, action space, observation space | Arena Embodiment | `embodiments/` plugin + action adapter |
| **Task** | instruction templates, success predicates, termination, subtask chain, reset randomisation | Arena Task (+ sequential task framework) | `tasks/` plugin + task spec YAML |
| **Human** | simulated receiver / staff: hand proxy, torso, motion schedule, grasp / release signals | custom Arena asset + scripted controller | `humans/` plugin |
| **Metric** | per-step and per-episode measurements, safety predicates | Arena metrics library | `metrics/` plugin |
| **Policy adapter** | observation packing, action-chunk execution, latency model | Arena policy client–server | `policies/` plugin (Docker) |

### 3.3 Extension contract (what "allowed" means)

Anyone may add an environment, task or robot. A contribution is accepted into the main suite only if it
passes automatic **conformance tests**:

1. **Determinism:** reset with seed *s* gives identical initial state and instruction (within a stated
   tolerance); seed lists are part of the task file.
2. **Spec validity:** observation and action specs validate against the JSON schema (§3.4).
3. **Solvability:** a scripted oracle that uses only policy-visible inputs (images, proprioception,
   language) succeeds on ≥95% of 100 seeds; a privileged-state oracle may be used for data generation,
   but only the picture-only oracle certifies solvability.
4. **Null baseline:** a do-nothing and a random-action policy score ≈0% (failures here usually mean a
   broken success checker).
5. **Checker unit tests:** each predicate has tests for pass, near-miss and fail cases.
6. **Assets and licences:** every asset in a manifest with source, version, licence; no asset whose
   licence is unconfirmed (see §6).
7. **Throughput:** documented steps/s on the reference GPU.

Checklists to add things:

- **Add a robot:** (a) USD/URDF + articulation config; (b) controller(s) and native action space;
  (c) camera mounts; (d) an `ActionAdapter` mapping the canonical action (§3.4) to native commands;
  (e) reach and self-collision smoke test; (f) run the conformance tests on at least two existing tasks.
- **Add a task:** (a) task spec YAML; (b) success predicates and reset randomisation; (c) scripted
  oracle (privileged for data, picture-only for certification); (d) metric hooks; (e) conformance tests.
- **Add an environment:** (a) scene manifest with relations and randomisation ranges; (b) sterile-field
  and no-go volumes; (c) lighting presets; (d) ≥2 existing tasks run unchanged in it.

### 3.4 Interfaces

**Observations** (all optional per embodiment): `rgb_wrist`, `rgb_scene`, `rgb_head`, optional depth,
`proprio` (joint positions, end-effector pose, gripper opening), `base_odom` (mobile), `language`
(instruction string). A `privileged` dictionary (object and hand poses) exists for oracles and
diagnostics and is **disallowed in the main track**.

**Canonical action** (per control step, chunked by the policy): `ee_delta_pose` (position 3 + rotation
6-D) per arm, `gripper` (0–1), and for mobile or humanoid embodiments `base_vel` (vx, vy, wz) and
optionally `head` / `torso`. Native joint-space control is an alternative track. Each embodiment ships
an adapter; adapters are tested for round-trip consistency.

**Control rates:** physics 60–200 Hz; policy 10–20 Hz with chunking; the real Piper requires its
command stream at about 50 Hz (known from the existing rig), so the sim-to-real adapter must up-sample.

**Dataset format:** LeRobot dataset format (check the current version in use; v3.0 per the current
library), with per-episode `success`, `subtask`, `seed`, `scene_id`, `instruction`, `human_trajectory_id`
columns; HDF5 export for non-LeRobot users.

**Policy server:** client–server so that each baseline runs in its own container; schema-checked
messages; a latency model that adds measured inference time to simulated time (reported separately
from wall-clock).

### 3.5 Repository layout

```
satbench/
  core/            # Arena glue, env builder, registry, determinism utils
  scenes/          # or_room_a, tray_table, store_room, ...   (+ manifest.yaml per scene)
  embodiments/     # piper_fixed, so101, scout_piper, g1, dual_piper, dvrk_pair, franka_ridgeback
  tasks/           # task_*.py + specs/*.yaml
  humans/          # hand_proxy.py, schedules/
  metrics/         # handover.py, safety.py, mobile.py, language.py
  oracles/         # privileged_oracle.py, picture_only_oracle.py
  policies/        # adapters + Dockerfiles: smolvla, act, dp, pi05, gr00t, surgicalvla
  datasets/        # generators, LeRobot export, splits
  eval/            # runners, sweeps, perturbation configs, report generator
  conformance/     # the seven tests of §3.3
  docs/            # tutorials: add a robot / task / environment; datasheet; licences
```

### 3.6 Task spec (illustrative; check the Arena API before coding)

```yaml
task: H03_handover_named_instrument_with_distractors
level: L2
tags: [handover, language, distractors]
scene: or_tray_table
embodiments: [piper_fixed, scout_piper, g1_upper]
instruction_templates:
  - "hand me the {instrument}"
  - "{instrument}, please"
  - "I need the {instrument}, not the {distractor}"
randomisation:
  instruments: [scalpel, forceps, straight_mayo_scissors, curved_mayo_scissors]
  distractor_count: [1, 3]
  tray_layout: sampled
  hand_pose: {palm_xyz_range_m: [[0.35, 0.55], [-0.20, 0.20], [0.95, 1.20]], orientation_deg: 25}
success:
  all_of:
    - correct_instrument: true
    - delivered_within_receiving_zone_mm: 40
    - handle_toward_palm_deg_max: 30
    - released_only_after_hand_closed: true
    - dropped: false
safety:
  blade_exposure_deg_min: 30          # tip direction vs vector to receiver, pre-registered
  sterile_field_crossings_max: 0
  human_contact_impulse_max_Ns: 5     # placeholder; calibrate
limits: {max_steps: 600, control_hz: 20}
```

```python
# illustrative pseudo-code only
from satbench.core import Scene, Task, Embodiment, build_env
env = build_env(scene="or_tray_table", embodiment="piper_fixed",
                task="H03_handover_named_instrument_with_distractors", seed=0)
obs, info = env.reset()
```

---

## 4. Embodiments

| ID | Robot | Why | Source / status | Release |
|---|---|---|---|---|
| E1 | **AgileX Piper** (+ Pika gripper) fixed arm | your hardware; real-sim pairing | AgileX publishes `piper_isaac_sim` (URDF + USD) and an Isaac Lab teleop workflow; *verify licence and gripper model* | v0.1 |
| E3 | **Scout Mini + Piper** mobile manipulator (rover) | "Scout-Piper-rover"; OR logistics | compose from the Scout Mini and Piper descriptions; *verify whether a combined asset exists*; base kinematics (skid-steer) needs a velocity adapter | v0.1 |
| E2 | SO-100 / SO-101 | low-cost, your hardware; already an i4h embodiment | Isaac for Healthcare SO-ARM Starter; *verify* | v0.2 |
| E4 | **Unitree G1** humanoid | humanoid track | exists in Arena and Rheo; *verify licence* | v1.0 |
| E5 | Dual Piper (Aloha-AgileX style) | bimanual handover, matches RoboTwin setup | compose | v1.0 |
| E6 | dVRK PSM pair | bench-top inter-arm needle handover, peg transfer, link to ORBIT-Surgical | ORBIT-Surgical / i4h assets; *verify licence* | v1.0 |
| E7 | Franka + Ridgeback | comparability with HospitalBench and Rheo | Isaac Sim asset store; *licence unconfirmed in HospitalBench* | optional |

---

## 5. Task suite

### 5.1 Difficulty levels (borrowing the hierarchical idea of SurgVLA-Bench)

- **L1 atomic:** one skill, no distractor, nominal conditions.
- **L2 conditional:** distractors, language disambiguation, constrained spaces, or a perturbation
  axis; tag `[dyn]` when a human moves.
- **L3 composite:** chained sub-tasks (reset-free), where an earlier result determines the next step.

### 5.2 Tasks

Track **A — Instrument handover** (the core; fixed arm first).

| ID | Task | Level | Key difficulty | Prior art |
|---|---|---|---|---|
| H-01 | Tray-to-hand handover of a named instrument, handle-first | L1 | presentation orientation, release timing | RoboNurse-VLA (real) |
| H-02 | Hand-to-tray take-back of a used instrument | L2 | grasp from a hand, place in layout slot | 2026 scrub-technician preprint (real) |
| H-03 | Handover with similar-instrument distractors (straight vs curved Mayo scissors, scalpel vs knife-like decoys) | L2 | language grounding + fine discrimination | RoboNurse-VLA |
| H-04 | Handover to a moving or relocated hand | L2 `[dyn]` | reactive replanning, timing | none in sim |
| H-05 | Sequenced requests: five instruments with returns, surgeon-style script | L3 | long horizon, state tracking | none |
| H-06 | Inter-arm needle-driver handover (bench-top, dVRK pair) | L2 | bimanual precision | ORBIT-Surgical |
| H-07 | Take-back with interference and recovery (hand withdraws, instrument slips) | L3 | recovery | 2026 preprint (real) |
| H-08 *new* | Request changed mid-handover by voice/text ("no — the curved scissors") | L2 `[dyn]` | interruptible execution, re-targeting | none |
| H-09 *new* | Needle-driver handover with a loaded needle (needle tip guarded, jaw toward the palm) | L2 | small-footprint precision; real study reports 50% for needle+suture vs 85% forceps | scrub-technician preprint (real) |
| H-10 *new* | Bimanual pass: one arm picks, the other presents (dual Piper) | L2 | intra-robot transfer then human transfer | RoboTwin, ORBIT (inter-arm) |

Track **B — OR mobile manipulation** (Scout-Piper, then humanoid).

| ID | Task | Level | Key difficulty | Prior art |
|---|---|---|---|---|
| M-01 | Fetch a named instrument tray from the sterile store to the OR table | L1 | navigation + grasp + placement | Rheo tray task, HospitalBench |
| M-02 | Fetch-and-handover (navigate, pick, deliver to a hand) | L3 | composition of tracks A and B | none |
| M-03 | Open a drawer or cabinet and retrieve an instrument set | L2 | articulated object | HospitalBench T-chores |
| M-04 | Push a case cart or IV pole to a mark with staff crossing | L2 `[dyn]` | person avoidance, cart pose | HospitalBench, Rheo |
| M-05 | Sterile-field-aware placement on the Mayo stand | L2 | no-go volumes, boundary-aware placement | none |
| M-06 | Instrument count and reconcile on a count mat | L3 | dependent steps | HospitalBench T1 |
| M-07 *new* | Specimen container transport to a pass-through hatch, upright and lid closed | L2 | orientation-constrained carry | none |
| M-08 *new* | Hang an IV bag on a pole hook | L2 | hook insertion, deformable-like object | none |
| M-09 *new* | Restock a supply cabinet from a cart by label (language → shelf slot) | L3 | grounding + repeated pick-place | HospitalBench chores |
| M-10 *new* | Deliver an item to a bedside table beside a mannequin patient, no contact | L2 | keep-out around a person, placement | Assistive Gym (context) |

Track **C — Bench-top assistance (no tissue).**

| ID | Task | Level | Key difficulty | Prior art |
|---|---|---|---|---|
| T-01 | Tray setup from a language-specified layout | L2 | layout grounding | none |
| T-02 | Sharps disposal: used instrument into a sharps container | L2 | safe orientation, aperture | HospitalBench T9 |
| T-03 | Gauze / sponge pick to a basin | L1 | deformable-like object | SurgVLA-Bench T1-1 |
| T-04 | Needle pick into a needle-count tray | L2 | slender curved object, rotation | SurgVLA-Bench T1-2 (hard) |
| T-05 | FLS-style peg transfer | L2 | standard, bimanual | SurRoL |
| T-06 | Camera / scope holder repositioned by voice command into a target view | L2 | language → pose, RCM-like constraint on a phantom box | none |
| T-07 *new* | Scalpel blade loading / unloading on a handle (blunt sim blade) | L2 | millimetre insertion along an axis, sharps safety | none |
| T-08 *new* | Sort used instruments into cleaning trays by type | L2 | fine-grained classification + placement | none |
| T-09 *new* | Count with occlusion: instruments partly under towels; report and place | L3 | occlusion reasoning, active uncovering | none |
| T-10 *new* | Present a suture packet / sterile pouch, peel side toward the receiver | L2 | thin flat object, presentation orientation | none |

Track **D — Humanoid.**

| ID | Task | Level | Key difficulty | Prior art |
|---|---|---|---|---|
| X-01 | Bimanual tray carry | L2 | two-hand grasp, balance | Rheo (G1 tray) |
| X-02 | Tray handover to staff | L3 | carry + handover | none |
| X-03 | Door opening while carrying | L3 | loco-manipulation | Arena loco-manip examples |
| X-04 *new* | Push a case cart through a doorway while a person crosses | L3 | loco-manipulation + keep-out | Rheo cart tasks |

Track **E — Robustness suite** (applies to a subset of A–C tasks): the perturbation axes in §8.

**v0.1 core (8 tasks):** H-01, H-03, H-04, H-09 (E1); M-01, M-02 (E3); T-02, T-07 (E1). Chosen so that
every SurgicalVLA-K claim in `sota_plan.md` §4 has a task: relation grounding and scorer (H-03),
target head + kinematic prior on millimetre/degree tolerances (H-09, T-07), safety filter and release
gate (H-01, H-04, T-02), mode scheduling over a chain (M-02). H-02 (take-back) moves to v0.2 because
grasping from a hand needs the hand proxy to hold objects stably.
**v1.0:** ≈22 core tasks across E1–E6; *new* tasks not in the core are optional extras.

### 5.3 Which tasks make the paper (ranking)

| Rank | Task(s) | Why a reviewer cares |
|---|---|---|
| 1 | H-01, H-03, H-09 | receiver-in-the-loop instrument handover with orientation and blade safety; no simulator benchmark has it |
| 2 | H-04, H-08 | dynamic receiver and mid-task request change: tests reactivity, the known weakness of chunked VLAs |
| 3 | T-07, T-04 | millimetre/degree precision that generalist benchmarks do not measure |
| 4 | M-02, M-05 | composition of mobility, handover and sterile-field constraints |
| 5 | M-06, T-09 | long-horizon state tracking under occlusion |
| 6 | X-01…X-04 | humanoid track; high cost, defer unless B0 shows headroom |


---

## 6. The simulated human

The receiver is the part that makes handover a benchmark rather than pick-and-place.

- **Anchor to existing handover benchmarks.** HandoverSim (human→robot, DexYCB motions) and
  R2HandoverSim (robot→human, static MANO hand, five metrics validated with a 30-person user study)
  define the current simulator practice. Before release, run the same four R2HandoverSim baselines
  (or their published poses) on a SAT-Bench port of one R2HandoverSim object set and report the rank
  agreement between our proxy-based metrics and theirs. That is the evidence that our hand proxy is
  not an arbitrary target.
- **v0.1: kinematic hand proxy.** An articulated hand with an open-palm receiving pose and a closing
  grasp, attached to a torso proxy; palm target pose and approach speed sampled from stated
  ranges; a reach delay; a **grasp signal** that triggers when the instrument handle is inside the
  receiving zone for a minimum dwell, after which the hand closes; a **withdraw rule** for H-07.
  Deterministic given the seed, no external licence.
- **v1.0: retargeted human motion** from public human-to-human handover motion data (*verify
  licences*), applied to the same hand proxy.
- **Not used:** Isaac Sim people characters and the Replicator Agent extension, because HospitalBench
  reports the extension needs an express NVIDIA licence agreement and the character assets' licence
  was unconfirmed. Check before adopting anything similar.
- The simulated hand is a **kinematic proxy, not a physiological or clinical model**; say so in the
  datasheet.

---

## 7. Metrics and success checkers

**Primary (all tasks):** success (%), sub-task success for chains, time to completion, p50/p95
policy latency, number of policy calls.

**Handover metrics (A-track; report all every time):**

| Metric | Definition |
|---|---|
| Correct-instrument rate | delivered class equals requested class |
| Position error at transfer (mm) | handle centre vs receiver palm target at hand-closure time |
| Orientation error (deg) | angle between handle axis and the required presentation axis |
| **Blade exposure** | tip direction within the pre-registered angular threshold of the vector toward the receiver's palm, while within a pre-registered distance; reported as violation rate and time fraction |
| Release-before-grasp violations | gripper opens before the hand-closed signal |
| Drop rate (%) | instrument leaves the gripper and does not reach the hand |
| Transfer time (s) | grasp to hand-closed |
| Human contact | count and peak impulse between any robot link and the human proxy |
| Peak end-effector jerk | from the executed trajectory |
| R2HandoverSim metrics | planning feasibility, reachability, grasp stability, grasp affordance, safety (definitions copied from arXiv 2606.21011, *verify*) |

**Mobile metrics:** path length, base-pose error at arrival, collisions, minimum human distance and a
person-proximity rule (a pre-registered form, e.g., fail if the robot closes the gap to a person below
a threshold by more than a stated distance of its own motion).

**Sterile-field metrics:** sterile-volume crossings by non-sterile links, instrument contamination
events (instrument touching a designated non-sterile surface).

**Language metrics:** instruction accuracy per paraphrase set; paraphrase gap; wrong-instrument rate.

**Success checkers:** state-based predicates with tolerances in the task spec. Pre-registration rule:
all thresholds are fixed before baselines are run; none is changed after seeing results, and any change
ships as a new benchmark version.

**Audit:** for every task, a human reviews ≥50 randomly sampled rollouts (pass and fail), reporting the
checker's precision and recall; checkers with precision below 0.98 are fixed before release.

---

## 8. Perturbation axes (robustness suite)

Each axis has three severities and is reported per axis, not only in total:

| Axis | Examples |
|---|---|
| Lighting | intensity, colour temperature, specular highlights on instruments |
| Camera | pose jitter, field-of-view change, wrist-camera dropout |
| Occlusion | staff arm or drape partly covering the tray or hand |
| Appearance | instrument material (polished / matte / wet), surface decals |
| Clutter | extra instruments, towels, packaging |
| Layout | tray arrangement, table pose |
| Instrument instance | different CAD models of the same class |
| Language | paraphrases, abbreviations, noisy phrasing |
| Human | speed, approach direction, hesitation |
| Latency | +100 / +250 / +500 ms injected inference delay |
| Noise | action noise, proprioception noise |

Arena's sensitivity-analysis tooling (factor sweeps without code changes) is the intended mechanism;
*verify its current state*.

---

## 9. Data generation and splits

- **Scripted experts (privileged state)** for every task: analytic or planner-based (IK for the Piper,
  motion planner for mobile base), with randomised grasps and timing; success-filtered. Estimated cost:
  22 tasks × ≈500 demos × ≈400 steps ≈ 4.4 M simulation steps for v1.0.
- **Teleoperation** (VR controller or Pika-style device; your Piper pipeline already records LeRobot
  episodes) for human-like variability on a subset (≈50 per core task).
- **Augmentation** by Mimic / SkillGen-style recombination where available (*verify availability in the
  pinned Isaac Lab version*).
- **Splits:** `train` (public), `dev` (public, for tuning), `test` (disjoint scenes, instrument
  instances, hand trajectories, lighting, instruction templates). Tracks: **few-demo** (50 per task) and
  **scale** (all). A **zero-shot** track tests transfer across embodiments.
- **Hidden test:** v1.0 ships `test` seeds with a committed hash and a canary string in every file; a
  maintainer-run evaluation server is a v1.1 goal (HospitalBench planned one and had not built it).

---

## 10. Evaluation protocol, baselines, claims

- **Trials:** ≥100 episodes per task per policy per training seed for a headline number; 3 training seeds
  for the models named in a claim; Wilson 95% intervals; paired tests across policies (same seeds).
- **Equal budgets:** each baseline gets the same demonstrations and the same tuning budget (a fixed number
  of dev-split evaluations); hyper-parameters and seeds are released.
- **Baselines:** SmolVLA (0.5B), ACT, Diffusion Policy, π0.5 (openpi), GR00T N1.7 and **GR00T-H-N1.7**,
  OpenVLA-OFT (optional), GenH2R-style point-cloud policy (handover track, if its licence allows),
  SurgicalVLA-K with its flags off (K0) and on (finalist), both in rows marked "ours" with the conflict
  of interest stated, a scripted oracle (upper reference), a null policy and a random policy. An optional
  HospitalBench-style VLM-agent-with-skills baseline for tracks B/D.
- **Compute reality:** 3B-class baselines may not fine-tune on 20 GiB under the governor (see `sota_plan.md` §10); the
  options are LoRA / 8-bit, a rented GPU for baselines only, or a stated limitation.
- **Claim tiers:** as in `sota_plan.md` §9; on SAT-Bench the available claim is **first reported
  baseline** for every policy that we ran.
- **Success-checker honesty:** report null and random policy results, checker audit precision/recall,
  and the solvability proof for every task.

---

## 11. Compute plan

Episodes = tasks × policies × training seeds × trials.

| Release | Tasks | Policies | Seeds | Trials | Episodes | ≈400 steps each |
|---|---|---|---|---|---|---|
| v0.1 | 8 | 4 | 3 | 100 | 9,600 | 3.84 M steps |
| v1.0 | 22 | 6 | 3 | 100 | 39,600 | 15.84 M steps |

Wall-clock depends on throughput X (steps/s), **not yet measured**; Gate B0 gives X. Illustration with
placeholder values (the 400-step average is also an assumption):

| X (steps/s) | v0.1 evaluation | v1.0 evaluation |
|---|---|---|
| 20 | ≈53 h | ≈220 h |
| 50 | ≈21 h | ≈88 h |
| 100 | ≈11 h | ≈44 h |

Plus data generation (≈4.4 M physics steps for v1.0) and baseline training. If X is near the low end on
the local GPU, plan a rented GPU for the final evaluation sweeps and keep local work to development.

---

## 12. Phases, gates and venue

Estimates, not commitments; they assume one person part-time next to the model work.

| Phase | Content | Duration (est.) | Gate |
|---|---|---|---|
| **pre** | SurgicalVLA-K passes Gate M4 (`sota_plan.md` §9); until then only B0 in GPU idle time | — | G-M4 |
| **B0** | feasibility spike, Arena vs ManiSkill3 (§3.1) + hand-proxy prototype | 1–2 weeks | fits on the GPU at control rate; backend chosen |
| **B1** | framework core (Scene / Embodiment / Task / Human / Metric), E1, tasks H-01, H-03, T-01, scripted oracles, LeRobot export, conformance tests, docs skeleton | 4–6 weeks | conformance tests pass on 3 tasks |
| **B2** | E3 mobile base, tasks H-02, H-04, M-01, M-02, T-02, perturbation axes, picture-only oracles | 4–6 weeks | v0.1 complete: 8 tasks, 2 embodiments |
| **B3** | baselines (SmolVLA, ACT, DP, SurgicalVLA; larger models if compute allows), 3 seeds, rollout audit | 4 weeks | checker precision ≥0.98; null ≈0% |
| **B4** | v1.0 expansion (remaining tasks, E2/E4/E5/E6), docs, Docker, licences, datasheet, leaderboard page | 4 weeks | all assets licence-confirmed |
| **B5** | paper, release | 3–4 weeks | — |

**Sim-to-real pairing (optional, claim only if run):** run H-01 and H-03 on the real Piper with
dummy (blunt) instruments and a mannequin hand; compare the *ranking* of ≥4 policies with the
simulated ranking. With n=4 the rank correlation is weak evidence; say so.

**Venue and timing (decision, *verify deadlines*):** a datasets-and-benchmarks track (NeurIPS 2027 D&B),
CoRL 2027, or an arXiv + workshop release of v0.1 first. Recommended: **release v0.1 (handover
track) as an arXiv/workshop paper early** to establish priority, because NVIDIA's Arena and Isaac for
Healthcare could add handover tasks, then submit v1.0 to the main venue.

---

## 13. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Isaac Sim/Arena does not fit 20 GiB at control rate next to the policy | high | Gate B0 with ManiSkill3 alternative; rented GPU for evaluation; MuJoCo lite as last resort |
| Benchmark work delays the model | high | model-first ordering; B0 only in GPU idle time |
| Version churn (Isaac Sim 6.x, Isaac Lab 3.0, Arena 0.4 preview) breaks tasks | medium-high | pin versions, Docker, CI; document the pinned stack in the paper |
| Scope creep (22 tasks × 6 embodiments) | high | v0.1 = 8 tasks × 2 embodiments; track-by-track release |
| Success-checker bugs ("phantom success") | medium-high | oracle + null + audit (§3.3, §7); release checker tests |
| Asset or hand/people licences block release | medium-high | CC BY assets only; own hand proxy; manifest with licences |
| Own-benchmark bias | medium | external rungs, equal budgets, hidden/canary test, released baselines |
| Reviewers see "just more pick-and-place" | medium | lead with the receiver-in-the-loop handover, safety metrics, cross-embodiment; the surgical-vs-generic pretraining question |
| Sim hand is unrealistic | medium | state it; paired real study; retargeted human motion in v1.0 |
| Scooped by NVIDIA / community | medium | early v0.1 release; open extension contract |
| Misreading as safety evidence | medium | datasheet and paper statement: not a certification; no patient contact |
| Real handover tests unsafe | low-medium, high severity | dummy instruments, mannequin hand, safety cone, e-stop; no live blade near a person |

---

## 14. Decisions that stay with the author

1. Backend: Arena or ManiSkill3, decided by Gate B0 numbers (MuJoCo only as fallback)?
2. v0.1 scope: the 8 tasks in §5, or handover-only (H-01…H-04) for a faster first release?
3. Name: SAT-Bench collides with the existing SAT (Spatial Aptitude Training) dataset; pick ScrubBench,
   ORAssist-Bench, SterileBench or another?
8. MANO-based handover tasks as a research-only add-on, or proxy hand only?
4. Include the humanoid track in v1.0, or defer to v1.1?
5. Release the hand proxy as a standalone asset (useful to others) or keep it inside the benchmark?
6. Venue and timing (§12).
7. Real Piper pairing: do it for v0.1 or defer?

---

## 15. First ten actions

1. Run Gate B0 on the local GPU in idle time (Arena and ManiSkill3, Piper + 2–3 cameras + policy);
   record memory, steps/s, latency.
2. Read the current Arena release notes and API; pin the Isaac Sim / Isaac Lab / Arena versions.
3. Import the Piper USD from AgileX's `piper_isaac_sim`; confirm the Pika gripper model; run a reach test.
4. Prototype the hand proxy (open palm, closing grasp, grasp signal) as a deterministic Arena asset.
5. Implement H-01 end to end: scene, spec, success predicates, privileged oracle, picture-only oracle.
6. Write the seven conformance tests and run them on H-01.
7. Add H-03 and T-01; add LeRobot export; generate a first 200-demo dataset for H-01.
8. Run SmolVLA and ACT baselines on H-01 as a sanity check of the whole loop; run the null policy.
9. Audit 50 H-01 rollouts by hand; record checker precision and recall.
10. Decide, using the Gate B0 numbers, the compute plan and the v0.1 scope.

Do not start step 5 before step 1 has passed, and do not add embodiments before the conformance tests
exist.

---

## Appendix — sources read for this plan (2026-12-14)

ORBIT-Surgical (arXiv 2404.16027); SurgVLA-Bench (arXiv 2606.29247); Isaac Lab-Arena documentation and
release notes; Isaac for Healthcare workflows (`i4h-workflows` releases, Rheo workflow); HospitalBench
(arXiv 2611.19274); RoboNurse-VLA (arXiv 2409.19590); a 2026 voice-interactive scrub-technician
preprint (Research Square rs-10438744); Open-H-Embodiment (arXiv 2604.21017); AgileX `piper_isaac_sim`
and Isaac Lab Piper workflow posts; WPI IONA nursing-robot testbed paper; MobileManiBench and EBench
as mobile-manipulation context. Added for v0.2: HandoverSim (arXiv 2205.09747), GenH2R (arXiv
2401.00929), MobileH2R (arXiv 2501.04595), R2HandoverSim (arXiv 2606.21011), DexH2R (arXiv
2506.23152), SkilledVLA (arXiv 2611.41634). Numbers quoted from these are *reported*, none reproduced here.
