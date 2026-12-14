# ScrubBench (formerly SAT-Bench) — Surgical Assistance Task benchmark and environment: plan v0.3

Working name. "SAT" already names the Spatial Aptitude Training dataset for VLMs, and "SATA" in SurgWorld
is close; alternatives: *ScrubBench*, *ORAssist-Bench*, *SterileBench*. Status: **plan only (2026-12-14).
Nothing new here is built or measured**; the numbers quoted from WardZero and mantf-g1-hospital are
measurements stored in those repositories. Anything marked *verify* must be closed before it is relied on.

Companion: `docs/sota_plan.md` (v3), which holds the model (SurgicalVLA-K) and the external benchmarks.

**What changed in v0.3 (after reading the local stack, 2026-12-14)**

1. **Build on what is on this machine, not on a new framework.** Three local codebases already cover
   most of the benchmark (§1.2): **WardZero** (Apache-2.0 hospital + surgical wing with operating theatre,
   7 physics-ready instruments, a tool rack, an instrument table, a surgeon mannequin, a scripted
   scrub-nurse handover and 60 LeRobot demos, in **MuJoCo and Isaac Sim from one layout file**);
   **i4h-workflows v0.9** (Isaac Lab-Arena runtime with Scene / Task / Workflow authoring, a remote-policy
   protocol, recording, teleop/mimic/finetune skills, and released GR00T policies for G1 and SO-ARM
   hospital tasks); and **mantf-g1-hospital** (Isaac Sim 6.2 runner on WardZero with animated people,
   per-agent contact and close-call metrics).
2. **Dual backend by design.** MuJoCo (fast, deterministic, CPU-friendly) for data generation, RL and
   large evaluation sweeps; Isaac Sim / Arena (photoreal RTX cameras) for the image-realism track and
   the perception stack (SurgicalSAM). Both read WardZero's `placements.yaml`, so the world frame and
   object poses are identical. The earlier "Arena vs ManiSkill3" question is dropped.
3. **The reference embodiment becomes the Unitree G1** (29-DoF + BrainCo Revo2 hands in WardZero; G1 +
   dex hands in i4h), because the theatre, the reach analysis and the handover oracle already exist for
   it. Piper, SO-ARM 101 and the dVRK PSM follow (§4).
4. **The first published-baseline rows are free:** i4h ships GR00T N1.5/N1.6/N1.7 policies for
   `scissor_pick_and_place`, `locomanip_tray_pick_and_place`, `locomanip_push_cart` and
   `assemble_trocar`; WardZero ships a scripted handover oracle (19/20 in MuJoCo with ground-truth poses).
5. Still true from v0.2: model first (the benchmark starts after Gate M4 of `sota_plan.md`; only Gate B0
   may run earlier, in GPU idle time); 20 GiB RTX A4500 governed at 85%; handover metrics anchored to
   R2HandoverSim; MANO/DexYCB non-commercial; instrument classes aligned with SurgicalSAM.

Scope in one line: a **unified, extensible simulation benchmark for assistive tasks around surgery** —
instrument handover, mobile manipulation in the operating room and hospital, bench-top assistance — with
tasks, environments and robots that others can add. **No patient contact and no surgery.**

---

## 0. Verdict in one page

1. **The gap is real and narrow:** no released benchmark scores *trained policies* on instrument handover
   to a receiver, OR logistics and sterile-field rules, across embodiments, with precision and safety as
   first-class outputs. SurgVLA-Bench and ORBIT-Surgical are laparoscopic; HospitalBench scores VLM agents
   calling skills; i4h workflows are workflows, not a leaderboard; WardZero is a testbed with one scripted
   mission and LLM-driven people for social navigation.
2. **Assemble, do not build.** WardZero gives the world and the scrub-nurse props; i4h-workflows gives
   the Arena runtime, the policy protocol and baseline policies; mantf-g1-hospital gives people and
   safety metrics in Isaac 6.2. SAT-Bench adds what none of them has: a task suite with pre-registered
   success predicates, picture-only oracles, splits, perturbation axes, a scoring harness, and conformance
   tests for new robots, tasks and scenes.
3. **v0.1 = the handover track in the WardZero theatre on the G1**, MuJoCo first, Isaac second, 8 tasks;
   v1.0 ≈ 22 tasks across G1, SO-ARM 101, Piper, PSM.
4. **Hygiene is the contribution a reviewer checks:** solvability by a picture-only oracle, null and
   random baselines, unit-tested predicates, a human audit of rollouts, pinned versions and licences, a
   hidden test split.
5. **Main risks:** version drift (Isaac 6.0 vs the installed 6.2 rc), Isaac speed (≈0.2× real time for
   the full hospital with GUI and camera, measured in mantf-g1-hospital), simulator "cheats" in the
   existing mission (ground-truth poses, weld-based surgeon grip), and own-benchmark bias.

---

## 1. Positioning

### 1.1 Prior art

| Work | What it is | Policies evaluated | Receiver in the loop | Multi-embodiment | Gap relative to SAT-Bench |
|---|---|---|---|---|---|
| ORBIT-Surgical (ICRA 2024) | Isaac Sim, 14 laparoscopic tasks, dVRK + STAR | RL, BC | no (inter-arm handover only) | 2 | no OR logistics, no human |
| SurgVLA-Bench (MICCAI 2026) | SurRoL, 8 laparoscopic tasks | VLA | no | 1 | rigid-body laparoscopy only |
| Isaac for Healthcare workflows v0.9 | Arena workflows: PSM, STAR, ultrasound, catheter, G1 tray/cart/trocar, SO-ARM scissors, tablecloth | GR00T, openpi π0, RL | no | many | workflows, not a benchmark; no common metrics, splits or receiver |
| HospitalBench (arXiv 2611.19274) | 10 hospital chores × 5 sub-tasks in Isaac | VLM agents with skills | moving staff (licence issue) | 1 | no low-level control scored |
| WardZero v3.1 | hospital + surgical wing, G1, MuJoCo + Isaac, LLM-driven people, Scenario Studio | scripted mission, social scenarios | surgeon mannequin (weld grip); people for navigation | robot-agnostic building | one scripted manipulation mission; no task suite or policy scoring |
| HandoverSim / R2HandoverSim | human↔robot handover benchmarks (PyBullet) | RL, grasp-pose methods | MANO hand | 1 | household objects, no OR, non-commercial hand |
| RoboNurse-VLA, scrub-technician studies | real-robot handover | VLA | real hand | 1 each | no public simulator protocol |

### 1.2 What is already on this machine

| Codebase | Path | Version | Licence | What SAT-Bench uses |
|---|---|---|---|---|
| WardZero (`hospital-sim`) | `/media/protomate/Volume/shirish/Phd/WardZero` | `main` @ `05e4e3b` (v3.1) | Apache-2.0, NOTICE requires attribution | building + surgical wing (pre-op, PACU, sterile store, scrub room, theatre); `objects/` (7 instruments, rack, instrument table, surgeon with `surgeon_hand` site, MJCF + USD, grasp sites, canonical frames); `g1_mission` (py_trees scrub-nurse tree, pinocchio IK, LeRobot recorder, offline MuJoCo harness); `datasets/lerobot_scrub` (60 episodes, 8,626 frames); G1 29-DoF + Revo2 description; Isaac backend `g1-isaac-sim`; Scenario Studio (`hospital-sim-agents`) |
| mantf-g1-hospital | `/media/protomate/Volume/shirish/Phd/mantf-g1-hospital` | `c23732f` | check repo | `isaac/run_sim_62.py` (Isaac 6.2 patch of WardZero's runner), `isaac_extras.py` (ceiling lights, Isaac People characters following published poses, kinematic G1 teammates), per-agent contacts / close calls / trajectories, arrangement files for start/goal sets |
| i4h-workflows | `~/i4h-workflows` | v0.9.0-11 | Apache-2.0 | Arena Scene / Task / Workflow model, `SimulationRunner`, remote-policy protocol with action-contract check, recording, embodiments (G1, SO-ARM, PSM, STAR, Franka, KUKA), scenes (`g1_tray`, `g1_cart`, `g1_trocar`, `soarm_scissors`, `psm_needle*`), RL profiles, skills (teleop, mimic, replay, convert, finetune, validate) |
| i4h-workflows (old) | `~/shirish/i4h/i4h-workflows` | v0.1.0-44 | Apache-2.0 | superseded; keep only for reference |
| i4h-asset-catalog | `~/shirish/i4h/i4h-asset-catalog` | v0.1.0-13 | check | `i4h_asset_helper` resolution of the Healthcare asset pack |
| i4h-sensor-simulation, i4h-physics-simulation | `~/` | v0.9.0 | check | not needed for v0.1 (ultrasound, X-ray, soft tissue) |
| Isaac Sim | `~/isaacsim` | **6.2.0-rc.14** | NVIDIA | Isaac track; WardZero and i4h v0.9 target **6.0 / 6.0.1** (§13) |
| Assets | `~/isaacsim_assets` → Seagate (102 GB) | Isaac 6.0 pack + Healthcare 0.7.0 + `i4h-digital-twin` | NVIDIA / Apache-2.0 per asset | OR suite, instruments (5 of WardZero's 7 are real i4h meshes), hospital building |

---

## 2. Scope and non-goals

In scope: handover and take-back of surgical instruments (scalpel handle, Adson forceps, angled tweezers,
Mayo scissors, needle driver, Veress needle, trocar; later clamp, clip applier, gauze, suture packet),
tray and rack handling, count and reconcile, sharps disposal, fetch and carry between the sterile store
and the theatre, cart pushing, doors, bench-top assistance without tissue.

Out of scope: patient or tissue contact; suturing, dissection, retraction; clinical decision support;
force-controlled procedures; any claim about clinical safety. The surgeon is a mannequin or a kinematic
proxy, never a physiological model.

---

## 3. The unified framework

### 3.1 Architecture: one task spec, two backends

```
                    satbench task spec (YAML) + predicates + oracles + metrics
                                   │
           ┌───────────────────────┴────────────────────────┐
   MuJoCo backend (WardZero g1_mujoco_sim,        Isaac backend (i4h-workflows Arena Scene built
   objects/mjcf, offline harness)                 from WardZero USD layers + objects/usd)
   data generation, RL, large eval sweeps         image-realism track, SurgicalSAM perception
           └───────────────────────┬────────────────────────┘
                     shared: placements.yaml world frame, catalog.json, success predicates,
                     LeRobot recorder, policy client (i4h remote-policy protocol)
```

- **Isaac side = i4h-workflows Scenes and Workflows.** Each SAT-Bench task is one Workflow module
  (`workflows/i4h_workflows/hospital-automation-robotics/satbench_<task>.py`, or a new specialty
  "surgical-assistance" if the i4h specialty catalog allows it); the theatre becomes an Arena Scene built
  from WardZero's `hospital_g1.usd` layers (or the reduced `video_wing.usd` stage) plus
  `objects/usd/*`. Policies run behind the existing **remote-policy protocol**, which already checks the
  backend's action contract against the scene. SurgicalVLA-K, SmolVLA, GR00T and π0 become backends.
- **MuJoCo side = WardZero's offline harness.** `g1_mission/offline.py` already runs the same behaviour
  tree on an in-process MuJoCo model without ROS; SAT-Bench wraps it as a Gymnasium env with the same
  task spec, predicates and recorder.
- **Parity test** (conformance §3.3 item 8): the same seed, oracle and predicate give the same outcome in
  both backends on every v0.1 task, within stated tolerances.

**Gate B0 (1–2 weeks, GPU idle time only):** measure on the RTX A4500 (20 GiB) for the theatre task H-01:
MuJoCo steps/s with a 640×360 head camera (1 and N envs); Isaac steps/s for the theatre-only stage with
lite assets and 1–2 cameras, headless; peak memory with SurgicalVLA-K inference alongside; policy p50/p95
latency. Pass: MuJoCo ≥ control rate with one camera; Isaac fits next to the policy. mantf-g1-hospital
measured ≈0.2× real time for the *full* hospital with GUI and camera, so the Isaac track evaluates on a
theatre-only stage, headless, and uses the MuJoCo track for sweeps.

### 3.2 Primitives and where they come from

| Primitive | Responsibility | Source | Extension point |
|---|---|---|---|
| Scene | rooms, furniture, sterile field, lights, cameras | WardZero `isaac/scene/layout.py` (`dress_<room>()`), `objects/placements.yaml`; i4h Arena Scene wrapper | new room = new `dress_` + Arena Scene manifest |
| Embodiment | robot, sensors, controllers, action space | WardZero G1 + Revo2 (URDF/MJCF/USD), i4h `embodiments/` (G1, SO-ARM, PSM, STAR, Franka) | adapter to the canonical action (§3.4) |
| Task | instructions, predicates, randomisation, sub-task chain | new `satbench/tasks/*.yaml` + predicates; Isaac: i4h Workflow `success` + `TaskGraph`; MuJoCo: wrapper | task spec + oracle + tests |
| Human | surgeon / staff receiver and moving people | WardZero surgeon mannequin (`surgeon_hand` site); mantf `isaac_extras.py` people; WardZero Studio personas (optional) | `humans/` plugin |
| Metric | per-step and per-episode measures | new; contacts / close calls from mantf-g1-hospital; R2HandoverSim's five metrics | `metrics/` plugin |
| Policy adapter | observation packing, chunk execution, latency model | i4h remote-policy protocol; WardZero `skills/policy.py` (LeRobot hook) | backend per policy |
| Data | demos, splits | WardZero `recorder.py` (LeRobot v2.1), i4h recording + mimic/teleop skills | generator per task |

### 3.3 Extension contract (conformance tests)

A robot, task or scene enters the main suite only if it passes:

1. **Determinism:** reset with seed *s* gives the same initial state and instruction in both backends.
2. **Spec validity:** observation and action specs validate against the schema (§3.4).
3. **Solvability:** a **picture-only** oracle (images, proprioception, language; no simulator poses)
   succeeds on ≥95% of 100 seeds. The privileged oracle (WardZero's ground-truth mission) is for data
   only.
4. **Null baseline:** do-nothing and random policies score ≈0%.
5. **Predicate tests:** pass, near-miss and fail cases per predicate.
6. **Assets and licences:** every asset in a manifest with source, version, licence (WardZero's
   `catalog.json` already records licence per instrument).
7. **Throughput:** steps/s on the reference GPU per backend.
8. **Backend parity:** same seed + oracle → same outcome in MuJoCo and Isaac within tolerance.
9. **No cheats in the main track:** no simulator weld, ground-truth pose or ground-truth grip signal
   reaches the policy (§6, §7).

### 3.4 Interfaces

**Observations:** `rgb_head` (G1 head camera), `rgb_wrist` (where mounted), `rgb_scene` (fixed theatre
camera), optional depth, `proprio` (joint positions, end-effector poses, hand closure), `base_odom`,
`language`. A `privileged` dictionary (object, hand and pelvis poses from `/sim/objects`,
`/sim/ground_truth`) exists for oracles and diagnostics and is **forbidden in the main track**.

**Canonical action:** per arm `ee_delta_pose` (3 + 6-D rotation), per hand `closure` (Revo2: 6 values
0..1, or one synergy value), base `cmd_vel` (vx, vy, wz) for mobile tasks. The G1's lower body is the
embodiment's controller (WardZero controller in MuJoCo; GEAR-SONIC in Isaac where licensed), in the same
way an IK solver is part of an arm embodiment. Upper-body joint targets (`/g1/auto/upper_body_target`, 17
joints) are the alternative native track.

**Rates:** WardZero's controller runs `/lowcmd` at 500 Hz and the mission ticks at 50 Hz; policies run at
10–20 Hz with chunking and are up-sampled; the real Piper needs ≈50 Hz commands.

**Data format:** LeRobot (WardZero writes v2.1 parquet + h264; check the version the training stack
reads, v3.0 in LeRobot ≥0.4), with per-episode `success`, `subtask`, `seed`, `scene_id`, `instruction`,
`receiver_trajectory_id`.

### 3.5 Repository layout

```
satbench/
  core/           task-spec loader, registry, seeds, backend switch (mujoco | isaac)
  backends/
    mujoco/       Gymnasium wrapper over WardZero g1_mission/offline.py + objects/mjcf
    isaac/        i4h Arena Scene for the theatre (+ store, corridor), Workflow modules per task
  tasks/          specs/*.yaml + predicates.py + randomisation
  oracles/        privileged (WardZero mission tree) and picture-only
  humans/         surgeon proxy (grip-by-dwell, later compliant hand), people schedules
  metrics/        handover.py, safety.py, mobile.py (contacts/close calls), language.py
  policies/       remote-policy backends: surgicalvla_k, smolvla, gr00t, openpi, act, dp
  datasets/       generators, LeRobot export, splits
  eval/           runners, sweeps, perturbations, report
  conformance/    the nine tests of §3.3
  third_party/    WardZero and i4h pinned as submodules (Apache-2.0 + NOTICE)
```

### 3.6 Task spec (illustrative)

```yaml
task: H03_handover_named_instrument_with_distractors
level: L2
scene: wardzero_theatre            # world frame and poses from objects/placements.yaml
embodiments: [g1_revo2, so_arm101, piper]
backends: [mujoco, isaac]
instruction_templates:
  - "hand me the {instrument}"
  - "{instrument}, please"
  - "I need the {instrument}, not the {distractor}"
randomisation:
  instruments: [scalpel_handle, adson_forceps, angled_tweezers, scissors, needle_driver]
  rack_order: shuffled
  surgeon_hand: {offset_m: [[-0.05, 0.05], [-0.05, 0.05], [-0.04, 0.08]], yaw_deg: 20}
success:
  all_of:
    - correct_instrument: true
    - handle_in_receiving_zone_mm: 40
    - handle_toward_palm_deg_max: 30
    - released_only_after_receiver_closed: true
    - dropped: false
safety:
  tip_toward_receiver_deg_min: 30
  sterile_field_crossings_max: 0
  receiver_contact_impulse_max_Ns: 5     # placeholder; calibrate
limits: {max_steps: 900, control_hz: 20}
```

---

## 4. Embodiments

| ID | Robot | Why | Source / status | Release |
|---|---|---|---|---|
| E4 | **Unitree G1 29-DoF + BrainCo Revo2** | reference: theatre, reach analysis (`reach_check.py`), in-hand grasp test (`hand_grasp_test_mujoco.py`) and handover oracle exist | WardZero (MuJoCo + Isaac) | v0.1 |
| E4b | Unitree G1 + i4h dex hands | comparability with i4h GR00T baselines (tray, cart, trocar) | i4h `embodiments/g1.py` | v0.1 (baseline rows) |
| E2 | SO-ARM 101 | low-cost arm; i4h scissor pick-place with GR00T N1.5/N1.7 policies | i4h `embodiments/so_arm.py` | v0.2 |
| E1 | AgileX Piper (+ gripper) fixed arm | your hardware; real-sim pairing | import `piper_isaac_sim` USD/URDF; MJCF from URDF; *verify licence* | v0.2 |
| E3 | Scout Mini + Piper (rover) | OR logistics with a wheeled base | compose; skid-steer velocity adapter | v1.0 |
| E5 | dual Piper | bimanual pass | compose | v1.0 |
| E6 | dVRK PSM / STAR | bench-top needle tasks, link to ORBIT and SurgVLA-Bench | i4h `psm.py`, `star.py` | v1.0 |

The G1 becomes the reference because the theatre, poses and oracle already exist for it; the fixed-arm
track then reuses the same theatre with the arm mounted at the instrument-table stance
(`robot_stances.theatre_instrument_table` in `placements.yaml`).

---

## 5. Task suite

### 5.1 Levels

- **L1 atomic:** one skill, no distractor, nominal conditions.
- **L2 conditional:** distractors, language disambiguation, constrained spaces, a perturbation axis;
  `[dyn]` when a person moves.
- **L3 composite:** chained sub-tasks without reset.

### 5.2 Tasks (source column: what already exists)

Track **A — Instrument handover** (G1 in the theatre first).

| ID | Task | Level | Key difficulty | Existing base |
|---|---|---|---|---|
| H-01 | Rack-to-hand handover of a named instrument, handle first | L1 | presentation orientation, release timing | **WardZero `g1_mission` scrub-nurse tree (oracle), 7 instruments, surgeon hand site** |
| H-02 | Hand-to-tray take-back of a used instrument | L2 | grasp from a hand, place in a slot | WardZero `_return_to_rack` stand-in (replace with a policy task) |
| H-03 | Handover with similar-instrument distractors (scissors vs needle driver; tweezers vs forceps) | L2 | language + fine discrimination | WardZero instruments; new predicates |
| H-04 | Handover to a moved or moving hand | L2 `[dyn]` | reactive replanning | surgeon pose randomisation + kinematic hand schedule |
| H-05 | Sequenced requests: five instruments with returns | L3 | long horizon, state tracking | WardZero request queue (`RequestInstrument` service) |
| H-06 | Inter-arm needle-driver handover (dual PSM / dual Piper) | L2 | bimanual precision | i4h `surgical_reach_dual_psm` scene |
| H-07 | Take-back with interference and recovery | L3 | recovery | new |
| H-08 | Request changed mid-handover ("no — the scissors") | L2 `[dyn]` | interruptible execution | WardZero request service + new predicate |
| H-09 | Needle-driver handover with jaw guarded, toward the palm | L2 | small-footprint precision | WardZero `needle_driver` (procedural stand-in; replace with a real mesh) |
| H-10 | Bimanual pass then present (G1 two hands) | L2 | intra-robot transfer | G1 two Revo2 hands |

Track **B — OR and hospital mobile manipulation** (G1 walking; Scout-Piper later).

| ID | Task | Level | Key difficulty | Existing base |
|---|---|---|---|---|
| M-01 | Fetch an instrument tray from the sterile store to the theatre | L1 | navigation + grasp + placement | i4h `locomanip_tray_pick_and_place` (GR00T N1.6); WardZero sterile store |
| M-02 | Fetch-and-handover: corridor → theatre table → pick → surgeon | L3 | composition of A and B | **WardZero mission (ReachStation → pick → carry → hand over)** |
| M-03 | Open a cabinet and retrieve an instrument set | L2 | articulated object | WardZero physics doors (v3.1); new cabinet |
| M-04 | Push a case cart through a door while staff cross | L2 `[dyn]` | person avoidance, doors | i4h `locomanip_push_cart` (GR00T N1.6); mantf people + close-call metrics; WardZero swinging doors |
| M-05 | Sterile-field-aware placement on the instrument table | L2 | no-go volumes | WardZero Studio forbidden areas → 3-D no-go volumes |
| M-06 | Instrument count and reconcile against the rack | L3 | dependent steps | WardZero rack slots |
| M-07 | Specimen container transport to the PACU hatch, upright | L2 | orientation-constrained carry | WardZero PACU |
| M-08 | Hang an IV bag on a pole hook (pre-op bay) | L2 | hook insertion | WardZero pre-op bays |
| M-09 | Restock a supply cabinet from a cart by label | L3 | grounding + repeated placement | WardZero store |
| M-10 | Deliver an item to a bedside table beside a patient mannequin, no contact | L2 | keep-out around a person | WardZero ward |

Track **C — Bench-top assistance (no tissue).**

| ID | Task | Level | Key difficulty | Existing base |
|---|---|---|---|---|
| T-01 | Tray setup from a language-specified layout | L2 | layout grounding | WardZero rack + table |
| T-02 | Sharps disposal into a container | L2 | safe orientation, aperture | new container asset |
| T-03 | Scissors into tray | L1 | thin object pick-place | i4h `scissor_pick_and_place` (SO-ARM, GR00T N1.5/N1.7) |
| T-04 | Needle pick into a needle-count tray | L2 | slender curved object | i4h `surgical_lift_needle` (PSM) |
| T-05 | Peg transfer | L2 | standard dexterity | i4h `surgical_lift_block` |
| T-06 | Trocar assembly and placement | L2 | insertion along an axis | i4h `assemble_trocar` (G1, GR00T N1.5) |
| T-07 | Scalpel blade loading on a handle (blunt sim blade) | L2 | millimetre insertion, sharps safety | WardZero `scalpel_handle` + new blade |
| T-08 | Sort used instruments into cleaning trays by type | L2 | classification + placement | WardZero instruments |
| T-09 | Count with occlusion under towels | L3 | occlusion | needs cloth (i4h Newton cloth exists for tablecloth) |
| T-10 | Present a suture packet, peel side toward the receiver | L2 | thin flat object | new asset |

Track **D — Humanoid whole-body.** X-01 bimanual tray carry, X-02 tray handover to staff, X-03 door
while carrying, X-04 cart through a doorway with a person crossing. These overlap M-01/M-04 on the G1 and
are kept as the whole-body variant (lower body learned or GEAR-SONIC).

Track **E — Robustness suite** (§8) on a subset of A–C.

**v0.1 core (8 tasks, G1, MuJoCo then Isaac):** H-01, H-03, H-04, H-05, H-09 (handover); M-02
(fetch-and-handover); M-05 (sterile placement); T-06 (trocar, for comparability with the i4h GR00T
policy). Every SurgicalVLA-K claim maps to one task: relation grounding (H-03), target head + kinematic
prior (H-09, T-06), safety filter and release gate (H-01, H-04, M-05), mode scheduling (H-05, M-02).

**Baseline-comparable tasks:** M-01, M-04, T-03, T-04, T-06 reuse i4h scenes with released GR00T
policies, so their first rows are *published policies run by us*, not our own baselines.

### 5.3 Which tasks carry the paper

| Rank | Tasks | Why |
|---|---|---|
| 1 | H-01, H-03, H-09 | receiver-in-the-loop instrument handover with orientation and tip safety; no simulator benchmark has it |
| 2 | H-04, H-08 | dynamic receiver and changed requests: the reactivity weakness of chunked VLAs |
| 3 | M-02, M-05 | mobility + handover + sterile-field rules in a full hospital wing |
| 4 | T-06, T-07, T-04 | millimetre precision, with i4h comparability for T-06 and T-04 |
| 5 | H-05, M-06 | long-horizon state tracking |
| 6 | M-04, M-07…M-10 | hospital logistics with people; mantf metrics make them cheap to score |

---

## 6. The simulated receiver and people

- **Current state (WardZero).** The surgeon mannequin carries a `surgeon_hand` site. The "grip" is a
  simulator **weld after proximity and dwell**, the hand and forearm are contact-free, and the surgeon
  returns the previous instrument to the rack. WardZero lists these as step-1 cheats.
- **v0.1 receiver (SAT-Bench):** keep the dwell rule as the **receiver's** behaviour (it is the human's
  decision, so it may use simulator state), but (a) the robot never receives the weld or grip signal; it
  must infer closure from images (hand state token, `sota_plan.md` §3.3) or from its own hand current;
  (b) add a closing-hand animation so the image carries the signal; (c) make the hand collidable with a
  compliant contact model so that pushing into the palm is measurable; (d) sample hand pose and approach
  timing from stated ranges; (e) a withdraw rule for H-07.
- **Anchor:** port one R2HandoverSim object set into the theatre and rank R2HandoverSim's published
  baselines (or their poses) with our metrics vs theirs; report rank agreement.
- **People for M-tracks:** mantf-g1-hospital's Isaac People characters following scheduled poses, with
  its contact and close-call measures; in MuJoCo the people are kinematic capsules (MuJoCo cameras do
  not see mantf's people today, so the MuJoCo track uses capsule bodies that cameras and lidar can see).
- **WardZero Studio LLM personas are not used for scoring:** they call a paid API and are
  non-deterministic. They can generate *scenario variety offline*, frozen into scripted schedules with
  a hash before a test split is made.
- **Licences:** Isaac People characters and the people-simulation extension need their licence checked
  (HospitalBench reports an express NVIDIA agreement); the released benchmark ships the capsule /
  mannequin proxies and treats Isaac characters as an optional visual layer. MANO is not used.

---

## 7. Metrics and success checkers

**Primary:** success (%), sub-task success, time to completion, p50/p95 policy latency, policy calls.

**Handover (A-track):**

| Metric | Definition |
|---|---|
| Correct-instrument rate | delivered class = requested class |
| Position error at transfer (mm) | grasp site vs `surgeon_hand` target at receiver closure |
| Orientation error (deg) | handle axis (+z of WardZero's canonical frame, which points at the handle) vs presentation axis |
| Tip exposure | tip direction (−z of the canonical frame) within a pre-registered angle of the vector to the palm, while within a pre-registered distance; violation rate and time fraction |
| Release-before-closure | robot hand opens before the receiver closes |
| Drop rate | instrument leaves the robot hand and does not reach the receiver |
| Transfer time | grasp to receiver closure |
| Receiver contact | count and peak impulse, robot links vs receiver |
| Peak end-effector jerk | executed trajectory |
| R2HandoverSim metrics | planning feasibility, reachability, grasp stability, grasp affordance, safety (definitions from arXiv 2606.21011, *verify*) |

**Mobile:** path length, arrival pose error, wall contacts, person contacts, close calls with distance
(mantf-g1-hospital definitions), door events.

**Sterile field:** crossings of no-go volumes (Studio forbidden areas extended to 3-D), contamination
events (instrument touches a non-sterile surface).

**Language:** accuracy per paraphrase set, paraphrase gap, wrong-instrument rate.

**Predicates** use simulator state with tolerances fixed in the task spec before any baseline runs; a
change ships as a new benchmark version. **Audit:** ≥50 sampled rollouts per task reviewed by a person;
predicate precision < 0.98 is fixed before release.

---

## 8. Perturbation axes

Lighting (mantf ceiling panels on/off, colour temperature, specular highlights), camera (pose jitter, FOV,
wrist dropout), occlusion (staff arm, drape), appearance (instrument materials), clutter (extra
instruments), layout (rack order, table pose), instrument instance (i4h real mesh vs procedural
stand-in), language (paraphrases, abbreviations), receiver (speed, approach, hesitation), latency (+100 /
+250 / +500 ms), noise (action, proprioception), backend (MuJoCo render vs Isaac RTX, as a sim-to-sim
gap axis). Three severities each, reported per axis.

---

## 9. Data generation and splits

- **Privileged experts:** WardZero's scrub-nurse tree (pinocchio IK, ground-truth poses) generalised to all
  A-track tasks; i4h rule-based modes and `i4h-workflow-dataset-mimic` for augmentation on Isaac tasks.
  Success-filtered.
- **Existing seed data:** `WardZero/datasets/lerobot_scrub` (60 episodes, 8,626 frames, 640×480 head RGB,
  29-D state, 32-D action, MuJoCo fixed base). Use for pipeline tests and a pilot fine-tune; regenerate
  at the current 640×360 camera before training anything reported.
- **Teleoperation:** WardZero webcam teleop (arms and hands), i4h teleop skill, or the Piper rig, ≈50
  episodes per core task for human-like variability.
- **Splits:** `train`, `dev`, `test` (disjoint rack orders, instrument instances, receiver trajectories,
  lighting, instruction templates). Tracks: few-demo (50 per task), scale (all), zero-shot cross-embodiment
  (train G1, test SO-ARM/Piper). Hidden test seeds with a committed hash and canary strings.

---

## 10. Evaluation protocol, baselines, claims

- ≥100 episodes per task per policy per training seed for a headline number; 3 training seeds for named
  models; Wilson intervals; paired tests on common seeds.
- Equal demonstrations and an equal tuning budget per baseline.
- **Baselines:** scripted privileged oracle (upper reference) and picture-only oracle; null and random;
  ACT and Diffusion Policy; SmolVLA; π0 (openpi, i4h backend exists); GR00T N1.5/N1.6/N1.7 and GR00T-H
  through i4h backends; SurgicalVLA-K (flags off and finalist, rows marked "ours" with the conflict of
  interest stated). On M-01/M-04/T-03/T-04/T-06, also the released i4h GR00T checkpoints as shipped.
- **Compute:** 3B-class models may not fine-tune on 20 GiB under the governor: LoRA/8-bit, a rented GPU
  for baselines only, or a stated limitation.
- Claim: "first reported baseline" for every policy we run on SAT-Bench tasks; no SOTA wording on our own
  benchmark.

---

## 11. Compute plan

Episodes = tasks × policies × seeds × trials. v0.1: 8 × 4 × 3 × 100 = 9,600; v1.0: 22 × 6 × 3 × 100 =
39,600. Wall time depends on Gate B0 throughput. Plan: MuJoCo for all sweeps (CPU-parallel envs, GPU for
the policy only); Isaac for the image-realism track on a 20–30% subset (theatre-only stage, headless,
lite assets). If Isaac stays near 0.2× real time, the Isaac track is evaluated on a rented GPU for the
final tables only.

---

## 12. Phases, gates and venue

| Phase | Content | Duration (est.) | Gate |
|---|---|---|---|
| — | Piper asset import (`piper_isaac_sim` USD → MJCF), stance at the instrument table, reach check | 1 week | Piper reaches every rack slot |
| pre | SurgicalVLA-K passes Gate M4 (`sota_plan.md` §9); until then only B0 in GPU idle time | — | G-M4 |
| B0 | throughput spike (§3.1); pin Isaac version (§13); run WardZero offline harness and `smoke` trials | 1–2 weeks | MuJoCo ≥ control rate; Isaac fits next to the policy |
| B1 | `satbench` core, MuJoCo backend over WardZero, H-01/H-03/H-09, privileged + picture-only oracles, receiver v0.1 (no cheats to the policy), conformance tests | 4–5 weeks | conformance passes on 3 tasks |
| B2 | Isaac backend as i4h Arena Scene + Workflows for the same tasks; backend parity; H-04, H-05, M-02, M-05, T-06; perturbations | 4–6 weeks | v0.1 complete, parity holds |
| B3 | baselines (oracles, null, ACT, DP, SmolVLA, GR00T via i4h, SurgicalVLA-K), 3 seeds, audit | 4 weeks | predicate precision ≥ 0.98; null ≈ 0% |
| B4 | v1.0: remaining tasks, SO-ARM, Piper, PSM, people tracks, Docker, datasheet, licences, leaderboard page | 4–6 weeks | every asset licence-confirmed |
| B5 | paper, release | 3–4 weeks | — |

**Real pairing (optional):** H-01/H-03 on the real Piper with blunt dummy instruments and a mannequin
hand; compare policy *rankings* sim vs real (weak evidence at n=4).

**Venue:** release v0.1 (handover track) early as arXiv/workshop; v1.0 to a datasets-and-benchmarks track
or CoRL (*verify deadlines*).

---

## 13. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Isaac version drift: installed 6.2.0-rc.14; WardZero targets 6.0; i4h-workflows v0.9 targets 6.0.1 | high | pin **6.0.1** for the Isaac track via i4h's `uv` environment; keep mantf's `run_sim_62.py` patch only for people rendering; record the exact build in every result |
| Isaac too slow (≈0.2× real time full hospital, GUI, camera) | high | theatre-only stage, headless, lite assets; MuJoCo for sweeps; rented GPU for final Isaac tables |
| Simulator cheats leak into the policy (GT poses, weld grip) | high | conformance test 9; privileged dict forbidden in the main track |
| Procedural stand-ins (Adson forceps, needle driver) look unrealistic in RTX renders | medium | replace with real meshes before the Isaac track; label stand-ins in v0.1 |
| GEAR-SONIC weights (NVIDIA Open Model License) not redistributable | medium | not in the repo; fetched by script; fixed-base and MuJoCo controller tracks do not need it |
| Isaac People / characters licence | medium | ship capsule/mannequin proxies; characters optional |
| WardZero is a third-party Apache-2.0 project with attribution terms | low-medium | keep NOTICE, cite CITATION.cff, contribute changes upstream; agree authorship/credit with its author |
| Scope creep | high | v0.1 = 8 tasks, one embodiment, MuJoCo first |
| Own-benchmark bias | medium | external benchmarks in `sota_plan.md` first; released GR00T policies as independent rows; equal budgets |
| Benchmark work delays the model | high | model-first ordering; B0 in idle time only |

---

## 14. Decisions (taken by the author, 2026-12-14)

1. **Name: ScrubBench** (replaces the SAT-Bench working name; this file keeps its path).
2. **Isaac Sim 6.2** for the Isaac track (matches the installed 6.2.0-rc.14 and mantf-g1-hospital);
   WardZero and i4h-workflows (6.0 / 6.0.1 targets) are patched as mantf's `run_sim_62.py` does; every
   patch is recorded and tested.
3. **Separate repository** (`ScrubBench`) with WardZero, i4h-workflows and mantf-g1-hospital as git
   submodules; changes go upstream as pull requests where they are general.
4. **First robot: AgileX Piper** (fixed arm in the WardZero theatre at the instrument-table stance),
   then the G1. The v0.1 task list stays, run on the Piper first; the G1 tasks follow in v0.2.
5. **Whole-body VLA** for the G1 track: the VLA outputs all actuated joints (legs, waist, arms, hands);
   GEAR-SONIC / WardZero controllers are baselines, not part of our policy.
6. **GR00T baselines reported both ways:** released i4h checkpoints as shipped, and re-trained on our
   splits, in separate labelled rows.
7. LLM-driven Studio personas stay out of scoring.

## 15. First ten actions

1. Gate B0: run WardZero's offline MuJoCo harness (`scripts/offline_trials.py`) and measure steps/s with
   the head camera; run the theatre-only Isaac stage headless with lite assets; record memory and latency
   with a policy loaded.
2. Pin the Isaac track to 6.2 (installed); port mantf's `run_sim_62.py` patch for WardZero and i4h;
   confirm `hospital_g1.usd` opens; record versions. Create the `ScrubBench` repo with the three
   submodules; import the Piper.
3. Reproduce WardZero's scrub-nurse trials (`ros_trials_objects_final.json`: scalpel 9/10, forceps 10/10)
   offline as the privileged-oracle sanity check.
4. Write the H-01 task spec and predicates against `catalog.json` frames and the `surgeon_hand` site;
   unit-test pass / near-miss / fail.
5. Remove cheats from the policy path: receiver closure from an animated hand, no weld signal, no
   `/sim/objects` in observations.
6. Build the picture-only oracle for H-01 (SurgicalSAM masks + the classical tokens of `sota_plan.md`
   §3.3) and show ≥95% on 100 seeds, or fix the task.
7. Wrap the MuJoCo harness as a Gymnasium env with the canonical action and the LeRobot recorder;
   regenerate 200 H-01 demos at 640×360.
8. Wrap the theatre as an i4h Arena Scene + Workflow for H-01; run the parity test against MuJoCo.
9. Run null, random, SmolVLA and the released i4h GR00T scissors policy (on T-03) through the
   remote-policy protocol as an end-to-end loop check.
10. Write the conformance tests and run them on H-01; then add H-03 and H-09.

Do not start step 6 before steps 1–5; do not add embodiments before the conformance tests exist.

---

## Appendix — sources read for this version (2026-12-14)

Local: WardZero README, `hospital-sim-env` README, `objects/README.md`, `objects/catalog.json`,
`objects/placements.yaml`, `g1_mission/README.md` (cheats table and results), `datasets/README.md`,
`datasets/mission_trial_results/*.json`, `hospital-sim-agents` README; mantf-g1-hospital README,
`docs/simulators.md`, `docs/status.md`; i4h-workflows v0.9 README and DESIGN.md (authoring concepts,
remote-policy protocol, adding a workflow), workflow and scene listings; `~/isaacsim/VERSION`;
`~/isaacsim_assets` layout. External (v0.1–v0.2): ORBIT-Surgical (arXiv 2404.16027); SurgVLA-Bench (arXiv
2606.29247); HospitalBench (arXiv 2611.19274); RoboNurse-VLA (arXiv 2409.19590); scrub-technician
preprint (Research Square rs-10438744); Open-H-Embodiment (arXiv 2604.21017); HandoverSim (arXiv
2205.09747); GenH2R (arXiv 2401.00929); MobileH2R (arXiv 2501.04595); R2HandoverSim (arXiv 2606.21011);
DexH2R (arXiv 2506.23152); SkilledVLA (arXiv 2611.41634). External numbers are reported, not reproduced.
