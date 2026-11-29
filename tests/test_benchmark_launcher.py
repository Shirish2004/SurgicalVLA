"""scripts/benchmark.py builds the right command for every benchmark x stage."""

from __future__ import annotations

import argparse

import pytest

import scripts.benchmark as bench

BENCHES = ["libero", "libero_plus", "robotwin", "vlabench"]


def _train(**kw):
    ns = argparse.Namespace(stage="sft", benchmark="libero", policy="surgicalvla", config=None, out=None, dry_run=True)
    vars(ns).update(kw)
    return [" ".join(c) for c in bench.train_cmds(ns, [])]


def _eval(tmp_path, **kw):
    ns = argparse.Namespace(
        benchmark="libero", checkpoint="lerobot/smolvla_libero", revision="abc", name=None, out=str(tmp_path),
        seeds=[1000], suites=None, tasks=None, local=False, dry_run=True,
    )
    vars(ns).update(kw)
    return [" ".join(c) for c in bench.eval_cmds(ns, [])]


@pytest.mark.parametrize("b", BENCHES)
def test_each_benchmark_has_its_own_sft_model_and_config(b):
    cmd = _train(benchmark=b)[0]
    assert f"configs/benchmarks/{b}/sft.yaml" in cmd and bench.DATASET[b] in cmd


@pytest.mark.parametrize("b", BENCHES)
def test_rl_runs_for_every_benchmark(b):
    cmds = _train(stage="rl", benchmark=b)
    rl = [c for c in cmds if "train_reinflow_grpo.py" in c]
    assert rl and f"configs/benchmarks/{b}/rl.yaml" in rl[0] and "-e sim-eval" in rl[0]
    served = any("lerobot-env-server" in c for c in cmds)
    assert served == (b not in ("libero", "libero_plus")), "RoboTwin / VLABench rollouts run in LeRobot's Docker images"
    if served:
        assert "--stop=true" in cmds[-1]


def test_smolvla_baselines_use_the_released_recipes():
    lib = _train(policy="smolvla")[0]
    assert "--policy.train_expert_only=false" in lib and "--steps=25000" in lib and "--batch_size=32" in lib
    assert "lerobot/vlabench_unified" in _train(policy="smolvla", benchmark="vlabench")[0]
    assert "train_robotwin_baseline.sh" in _train(policy="smolvla", benchmark="robotwin")[0]


def test_libero_eval_runs_every_suite_in_the_canonical_image_then_aggregates(tmp_path):
    cmds = _eval(tmp_path)
    runs = [c for c in cmds if "eval_libero_baseline.py run" in c]
    assert len(runs) == 4 and all("--env-type libero" in c and "--server-endpoint" in c for c in runs)
    assert "aggregate" in cmds[-1] and sum("lerobot-env-server" in c and "--stop" not in c for c in cmds) == 4
    local = [c for c in _eval(tmp_path, local=True) if "eval_libero_baseline.py run" in c]
    assert local and not any("--server-endpoint" in c for c in local)


def test_libero_plus_uses_server_and_one_episode_per_variant(tmp_path):
    cmds = _eval(tmp_path, benchmark="libero_plus", suites=["libero_spatial"])
    assert "lerobot-env-server" in cmds[0] and "--stop=true" in cmds[2]
    assert "--n-episodes 1" in cmds[1] and "--server-endpoint" in cmds[1]
    import yaml

    cfg = yaml.safe_load(next(tmp_path.glob("server_libero_plus_*.yaml")).read_text())
    assert cfg["sim"]["task"] == "libero_spatial"
    assert "task_ids" not in cfg["sim"]["kwargs"]["gym_kwargs"], "full protocol evaluates every variant"


def test_robotwin_eval_is_100_episodes_per_task(tmp_path):
    cmds = _eval(tmp_path, benchmark="robotwin", checkpoint="outputs/none", revision=None, tasks=["beat_block_hammer"])
    ev = [c for c in cmds if "lerobot_eval.py" in c]
    assert ev and all("--eval.n_episodes=100" in c and "--env.type=robotwin" in c for c in ev)
    assert len(bench.ROBOTWIN_TASKS) == 50


def test_vlabench_eval_covers_both_suites_at_10_episodes(tmp_path):
    cmds = _eval(tmp_path, benchmark="vlabench", checkpoint="lerobot/smolvla_vlabench", seeds=[1000, 2000, 3000])
    ev = [c for c in cmds if "lerobot_eval.py" in c]
    assert len(ev) == 6, "2 suites x 3 seeds"
    assert all("--eval.n_episodes=10" in c and "--env.type=vlabench" in c for c in ev)
    assert len(bench.VLABENCH_PRIMITIVE) == 21 and len(bench.VLABENCH_COMPOSITE) == 22
    assert sum("lerobot-env-server" in c and "--stop=true" not in c for c in cmds) == 2


def test_pipeline_trains_every_benchmark_before_any_eval(capsys):
    args = argparse.Namespace(benchmarks=BENCHES, libero_plus=True, skip_sft=False, skip_rl=False, dry_run=True)
    bench.pipeline(args, [])
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("$")]
    train = [i for i, line in enumerate(lines) if "scripts/train.py" in line or "train_reinflow_grpo.py" in line]
    evals = [i for i, line in enumerate(lines) if "lerobot_eval.py" in line or "eval_libero_baseline.py run" in line]
    assert len(train) == 2 * len(BENCHES) and evals and max(train) < min(evals)
    assert any("--env-type libero_plus" in line for line in lines)


def test_every_arm_sets_every_switch_and_shares_the_protocol():
    spec = bench.load_arms()
    outs = {}
    for arm in spec["arms"]:
        out, over = bench.arm_overrides(spec, arm, "libero_spatial", 0)
        keys = {o.split("=", 1)[0] for o in over}
        assert set(spec["switches"]) <= keys
        shared = sorted(o for o in over if o.split("=", 1)[0] in {"run.steps", "run.batch_size", "run.grad_accum", "dataset.episodes"})
        outs[arm] = shared
    assert len({tuple(v) for v in outs.values()}) == 1  # identical steps, batch and data for every arm


def test_each_comparison_differs_only_in_the_factor_under_test():
    spec = bench.load_arms()
    expected = {"aux_only": {"smolvla_moe.aux_vision"}, "objtok_only": {"smolvla_moe.object_input"},
                "frozen_control": {"smolvla_moe.object_input"}, "full": {"smolvla_moe.moe_variant"},
                "full_moe_matched": {"smolvla_moe.moe_variant"}, "cot_latent": {"smolvla_moe.latent_cot"},
                "vision_lora": {"smolvla_moe.vlm_lora_rank"}, "vision_lora_vis": {"smolvla_moe.vlm_lora_parts"},
                "full_lora": {"smolvla_moe.vlm_lora_rank"},
                "orient_tokens": {"smolvla_moe.orient_conditioning"}, "orient_film": {"smolvla_moe.orient_conditioning"},
                "orient_both": {"smolvla_moe.orient_conditioning"}, "orient_axis": {"smolvla_moe.orient_object_axis"},
                "anticipate": {"smolvla_moe.anticipation"}, "subgoal": {"smolvla_moe.subgoal"},
                "indicators": {"smolvla_moe.indicators"}, "full_v2_no_orient": {"smolvla_moe.orient_conditioning"},
                "full_v2_no_anticipate": {"smolvla_moe.anticipation"}, "full_v2_no_subgoal": {"smolvla_moe.subgoal"},
                "full_v2_no_indicators": {"smolvla_moe.indicators"}, "moe_symmetry_broken": {"smolvla_moe.moe_symmetry_break"},
                "full_dense_param_matched": {"smolvla_moe.moe_variant"}}
    for arm, factor in expected.items():
        a, b = spec["arms"][arm]["set"], spec["arms"][spec["arms"][arm]["compare_to"]]["set"]
        assert {k for k in a if a[k] != b[k]} == factor, arm


def test_final_architecture_is_the_sft_default():
    import yaml

    spec = bench.load_arms()
    for b in ("libero", "libero_plus", "robotwin", "vlabench"):
        cfg = yaml.safe_load(open(f"configs/benchmarks/{b}/sft.yaml"))
        for key, want in spec["arms"]["full"]["set"].items():
            section, name = key.split(".")
            if key == "smolvla_moe.cot_curriculum_steps":
                assert cfg[section][name] > 0
            else:
                assert cfg[section][name] == want, (b, key)


def test_v2_ladder_dry_run_lists_the_new_arms(capsys):
    bench.ablate(argparse.Namespace(suite="libero_spatial", arms=["v2"], seeds=[0], steps=None, dry_run=True), [])
    out = capsys.readouterr().out
    for arm in ("anticipate", "subgoal", "orient_both", "full_v2_no_orient", "moe_symmetry_broken", "full_dense_param_matched"):
        assert f"outputs/ablations/libero_spatial/{arm}/seed0" in out
    assert "smolvla_moe.anticipation=true" in out


def test_ablate_dry_run_trains_then_evaluates(capsys):
    bench.ablate(argparse.Namespace(suite="libero_object", arms=None, seeds=[0], steps=None, dry_run=True), [])
    out = capsys.readouterr().out
    assert "outputs/ablations/libero_object/smolvla/seed0" in out and "outputs/ablations/libero_object/full/seed0" in out
    assert "smolvla_moe.object_input=none" in out and "smolvla_moe.object_input=objects" in out


def test_paired_comparison_matches_starting_states():
    from scripts.compare_arms import compare, mcnemar_exact

    rows = lambda succ, ts: [{"suite": "s", "seed": "seed1000", "task": f"t{i // 10}", "init_state": i % 10,  # noqa: E731
                              "success": bool(x), "train_seed": ts} for i, x in enumerate(succ)]
    a = rows([0] * 20, "seed0")
    b = rows([1] * 10 + [0] * 10, "seed0")
    r = compare(a, b, n_boot=200)["s"]
    assert r["episodes"] == 20 and r["diff_b_minus_a"] == 0.5 and r["b_only_success"] == 10
    assert r["mcnemar_p"] == mcnemar_exact(10, 0) < 0.01
    assert r["ci95_cluster_bootstrap"][0] > 0


def test_init_state_is_the_episode_index():
    from scripts.eval_libero_baseline import init_state_of

    assert [init_state_of(i) for i in (0, 9, 10, 49)] == [0, 9, 10, 49]


FRONTAL = {"libero": "observation.images.image", "robotwin": "observation.images.cam_high",
           "vlabench": "observation.images.image", "libero_plus": "observation.images.front"}


@pytest.mark.parametrize("b", sorted(bench.CACHE))
def test_every_benchmark_labels_its_frontal_camera_and_training_pins_it(b, monkeypatch):
    import yaml

    calls = []
    monkeypatch.setattr(bench, "execute", lambda cmds, dry: calls.extend(cmds))
    args = argparse.Namespace(benchmark=b, suite={"libero": "libero_spatial", "robotwin": "subset10"}.get(b, "subset"), limit=None, stride=None,
                              input_stride=None, gpu_mem_gb=None, upload_repo=None, no_traces=True, dry_run=True)
    bench.cache(args, [])
    label = calls[0]
    assert label[label.index("--camera") + 1] == bench.CACHE[b]["camera"] == FRONTAL[b]
    sft = bench.ROOT / "configs" / "benchmarks" / b / "sft.yaml"
    labeler = yaml.safe_load(sft.read_text())["aux"]["expect"]["labeler"]
    assert (labeler["stride"], labeler["input_stride"]) == (bench.CACHE[b]["stride"], bench.CACHE[b]["input_stride"])
    assert labeler["camera"] == FRONTAL[b]


def test_subset_takes_a_fixed_number_per_task_and_is_seeded():
    from scripts.subset_episodes import subset

    tasks = {e: ("a" if e < 10 else "b" if e < 13 else "c") for e in range(14)}
    chosen = subset(tasks, 2, 0)
    assert chosen == subset(tasks, 2, 0) and chosen == sorted(chosen)
    per = {t: sum(tasks[e] == t for e in chosen) for t in "abc"}
    assert per == {"a": 2, "b": 2, "c": 1}  # all of a task with fewer episodes


def test_take_shard_splits_episodes_into_disjoint_covering_parts():
    from surgicalvla.pseudolabels.cache import take_shard

    eps = list(range(10, 33))
    parts = [take_shard(eps, f"{i}/4") for i in range(4)]
    assert sorted(e for p in parts for e in p) == eps and take_shard(eps, None) == eps
    with pytest.raises(SystemExit):
        take_shard(eps, "4/4")


def test_cache_workers_run_labels_then_traces_in_parallel_shards(monkeypatch):
    stages = []
    monkeypatch.setattr(bench, "execute_parallel", lambda cmds, dry, logs, threads: stages.append((cmds, logs, threads)))
    monkeypatch.setattr(bench.os, "cpu_count", lambda: 12)
    args = argparse.Namespace(benchmark="libero", suite="libero_spatial", limit=None, stride=None, input_stride=None,
                              gpu_mem_gb=14, upload_repo=None, no_traces=False, dry_run=True, workers=3)
    bench.cache(args, [])
    assert [s[0][0][s[0][0].index("python") + 1] for s in stages] == ["scripts/make_pseudolabels.py", "scripts/make_cot_traces.py"]
    for cmds, logs, threads in stages:
        assert [c[c.index("--shard") + 1] for c in cmds] == ["0/3", "1/3", "2/3"]
        assert len(set(logs)) == 3 and threads == 4


@pytest.mark.parametrize("b", ["libero", "libero_plus", "vlabench"])
def test_training_reads_the_local_dataset_copy_when_present(b, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "DATA_ROOT", str(tmp_path))
    assert f"dataset.root=null" in _train(benchmark=b)[0]  # no local copy: Hugging Face cache
    monkeypatch.setattr(bench, "ROOT", tmp_path / "repo")
    for k in bench.ROOT_ENV.values():
        monkeypatch.delenv(k, raising=False)
    local = tmp_path / bench.LOCAL_DIR[b][0]
    (local / "meta").mkdir(parents=True)
    (local / "meta" / "info.json").write_text("{}")
    assert f"dataset.root={local}" in _train(benchmark=b)[0]



@pytest.mark.parametrize("b", ["libero", "vlabench", "libero_plus"])
def test_sft_trains_on_every_episode_of_the_dataset(b):
    """Full run: no episode subset in the SFT configs (the cache is built with --suite all)."""
    import yaml

    ds = yaml.safe_load((bench.ROOT / "configs" / "benchmarks" / b / "sft.yaml").read_text())["dataset"]
    assert not ds.get("episodes") and not ds.get("episode_blocks") and ds.get("root") is None


@pytest.mark.parametrize("b", ["libero", "vlabench", "libero_plus"])
def test_cache_suite_all_labels_and_scores_every_episode(b, monkeypatch):
    calls = []
    monkeypatch.setattr(bench, "execute", lambda cmds, dry: calls.extend(cmds))
    args = argparse.Namespace(benchmark=b, suite="all", limit=None, stride=None, input_stride=None, gpu_mem_gb=None,
                              upload_repo=None, no_traces=False, dry_run=True, workers=1, max_gb=100.0, no_videos=True)
    bench.cache(args, [])
    for cmd in calls:
        assert cmd[cmd.index("--episodes") + 1] == "0:"
    assert "--save-videos" not in calls[0] and calls[0][calls[0].index("--max-gb") + 1] == "100.0"


def test_episode_list_reads_open_ranges_lists_and_files(tmp_path):
    from surgicalvla.pseudolabels.cache import episode_list

    f = tmp_path / "eps.json"
    f.write_text("[4, 2]")
    assert episode_list("0:", 5) == [0, 1, 2, 3, 4] and episode_list("3:9", 5) == [3, 4]
    assert episode_list("1,7", 5) == [1, 7] and episode_list(str(f), 5) == [4, 2]
