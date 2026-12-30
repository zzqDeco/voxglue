# SPDX-License-Identifier: Apache-2.0
"""Unit tests for declarative experiment orchestration, remote agent, and Colab ops CLI."""

from __future__ import annotations

import hashlib
import os
import tarfile
from pathlib import Path

import pytest

from voxglue.colab_ops import (
    build_arg_parser as build_colab_arg_parser,
    build_mirror_plan,
    build_remote_probe_invocation,
    pack_source_archive,
    resolve_colab_bin,
    wait_for_local_files,
)
from voxglue.experiment import (
    ExperimentSpec,
    RuntimePaths,
    build_comparison_table,
    build_train_v3_command,
    resolve_corpus_dir,
    resolve_dynamic_baselines,
    should_skip_completed_stage,
    summarize_training_history,
)
from voxglue.remote_agent import (
    extract_latest_status_line,
    is_pid_alive,
    read_pid_file,
    reassemble_chunks,
    tail_log_delta,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "configs" / "experiments"


def test_experiment_yaml_specs_load_and_validate(tmp_path: Path) -> None:
    expected_files = (
        "v5_32ep_scratch.yaml",
        "v5_32ep_warm_v43.yaml",
        "v5_60ep_scratch.yaml",
        "v5_s2_microcal_ablation.yaml",
    )
    loaded: dict[str, ExperimentSpec] = {}
    for fname in expected_files:
        spec = ExperimentSpec.from_yaml(EXPERIMENTS_DIR / fname)
        loaded[fname] = spec
        assert spec.stages
        for stage in spec.stages:
            assert (REPO_ROOT / stage.config_relpath).is_file()

    spec_60 = loaded["v5_60ep_scratch.yaml"]
    assert spec_60.experiment_id == "v5_60ep_scratch"
    assert spec_60.remote_prefix == "pipeline_v5_60ep"
    assert spec_60.done_flag == "/content/ALL_DONE_V5_60EP"
    assert spec_60.report_prefix == "v5_60ep_issue8_benchmark"
    assert [s.name for s in spec_60.stages] == ["dfnet3_v5_60ep", "general_v5_60ep"]
    for stage in spec_60.stages:
        assert stage.epochs == 48
        assert stage.stage2_epochs == 12
        assert stage.ema_decay == pytest.approx(0.9965)
        assert stage.max_draws_per_epoch == 20350
    assert [b.name for b in spec_60.baselines] == [
        "v5_32ep_scratch",
        "v5_32ep_warm",
        "v4.3",
        "v4.2_full",
    ]

    spec_warm = loaded["v5_32ep_warm_v43.yaml"]
    assert all(s.lr == pytest.approx(0.000125) for s in spec_warm.stages)
    assert all(s.new_params_lr_mult == pytest.approx(2.0) for s in spec_warm.stages)
    assert all(len(s.init_weights_candidates) == 2 for s in spec_warm.stages)

    spec_mc = loaded["v5_s2_microcal_ablation.yaml"]
    assert spec_mc.experiment_id == "v5_s2_microcal_ablation"
    assert [s.name for s in spec_mc.stages] == ["dfnet3_v5_s2_microcal", "general_v5_s2_microcal"]
    for stage in spec_mc.stages:
        assert stage.epochs == 0
        assert stage.stage2_epochs == 3
        assert stage.stage2_lr == pytest.approx(1.2e-5)
        assert stage.stage2_reset_optimizer is True
        assert stage.stage2_repeats == 1
        assert stage.stage2_replay_ratio == pytest.approx(0.55)
        assert stage.ema_decay == pytest.approx(0.998)
        assert len(stage.init_weights_candidates) == 3

    bad_yaml = tmp_path / "bad_spec.yaml"
    bad_yaml.write_text(
        "experiment_id: bad\ntitle: Bad\nremote_prefix: p\ndone_flag: /tmp/d\n"
        "report_prefix: r\nstages:\n  - name: s1\n    profile: general\n"
        "    config_relpath: configs/voxglue_v5_general.yaml\n    epochs: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="epochs >= 1"):
        ExperimentSpec.from_yaml(bad_yaml)


def test_experiment_build_train_v3_command_and_stage_skip(tmp_path: Path) -> None:
    drive_corpus = tmp_path / "drive_corpus"
    local_corpus = tmp_path / "local_corpus"
    local_corpus.mkdir()
    assert resolve_corpus_dir(drive_corpus, local_corpus) == local_corpus
    (drive_corpus / "shards").mkdir(parents=True)
    assert resolve_corpus_dir(drive_corpus, local_corpus) == drive_corpus

    paths = RuntimePaths(
        repo_dir=REPO_ROOT,
        corpus_dir=drive_corpus,
        local_corpus_dir=local_corpus,
        runs_dir=tmp_path / "runs",
        work_root=tmp_path / "work",
        drive_runs_dir=None,
        report_out_dir=tmp_path / "out",
    )

    spec_60 = ExperimentSpec.from_yaml(EXPERIMENTS_DIR / "v5_60ep_scratch.yaml")
    cmd = build_train_v3_command(spec_60.stages[0], paths, python_executable="/usr/bin/python3")
    assert cmd[:4] == ["/usr/bin/python3", "-u", "-m", "voxglue.train_v3"]
    assert "--epochs" in cmd and cmd[cmd.index("--epochs") + 1] == "48"
    assert "--stage2-epochs" in cmd and cmd[cmd.index("--stage2-epochs") + 1] == "12"
    assert "--ema-decay" in cmd and cmd[cmd.index("--ema-decay") + 1] == "0.9965"
    assert "--max-draws-per-epoch" in cmd and cmd[cmd.index("--max-draws-per-epoch") + 1] == "20350"
    assert "--amp" in cmd and "--auto-batch" in cmd and "--resume" in cmd and "--export-on-finish" in cmd

    # Warm-start command with resolved --init-weights, --lr, --new-params-lr-mult
    init_ckpt = tmp_path / "v43_best.pt"
    init_ckpt.write_bytes(b"ckpt")
    warm_spec_yaml = tmp_path / "warm.yaml"
    warm_spec_yaml.write_text(
        f"""
experiment_id: warm_test
title: Warm Test
remote_prefix: pipe_warm
done_flag: /tmp/done
report_prefix: rep_warm
stages:
  - name: g_warm
    profile: general
    config_relpath: configs/voxglue_v5_general.yaml
    epochs: 24
    stage2_epochs: 8
    lr: 0.000125
    new_params_lr_mult: 2.0
    init_weights_candidates:
      - {tmp_path / 'missing.pt'}
      - {init_ckpt}
""",
        encoding="utf-8",
    )
    warm_spec = ExperimentSpec.from_yaml(warm_spec_yaml)
    warm_cmd = build_train_v3_command(warm_spec.stages[0], paths)
    assert warm_cmd[warm_cmd.index("--lr") + 1] == "0.000125"
    assert warm_cmd[warm_cmd.index("--new-params-lr-mult") + 1] == "2.0"
    assert warm_cmd[warm_cmd.index("--init-weights") + 1] == str(init_ckpt)

    # Resume stage-skip logic
    assert not should_skip_completed_stage(0, spec_60.stages, paths)
    s0_save = paths.stage_save_dir(spec_60.stages[0].name)
    s0_save.mkdir(parents=True)
    (s0_save / "best.pt").write_bytes(b"best")
    assert not should_skip_completed_stage(0, spec_60.stages, paths)

    s1_work = paths.stage_work_dir(spec_60.stages[1].name)
    s1_work.mkdir(parents=True)
    (s1_work / "latest.pt").write_bytes(b"latest")
    assert should_skip_completed_stage(0, spec_60.stages, paths)
    assert not should_skip_completed_stage(1, spec_60.stages, paths)


def test_experiment_history_summary_and_comparison_table() -> None:
    history = [
        {"epoch": 0, "in_stage2": False, "val": {"loss": 1.2224}},
        {"epoch": 1, "in_stage2": False, "val": {"loss": 1.2601}},
        {"epoch": 18, "in_stage2": False, "val": {"loss": 1.2190}},
        {"epoch": 25, "in_stage2": True, "val": {"loss": 1.2095}},
        {"epoch": 32, "in_stage2": True, "val": {"loss": 1.2110}},
    ]
    summary = summarize_training_history(history)
    assert summary["num_epochs"] == 4
    assert summary["ep0_val_loss"] == pytest.approx(1.2224)
    assert summary["best_s1_epoch"] == 18
    assert summary["best_s1_val_loss"] == pytest.approx(1.2190)
    assert summary["best_epoch"] == 25
    assert summary["best_val_loss"] == pytest.approx(1.2095)
    assert summary["final_val_loss"] == pytest.approx(1.2110)

    spec_60 = ExperimentSpec.from_yaml(EXPERIMENTS_DIR / "v5_60ep_scratch.yaml")
    stage_reports = {
        "dfnet3_v5_60ep": {"checkpoint_epoch": 54, "voxglue": {"loss": 1.895000}},
        "general_v5_60ep": {"checkpoint_epoch": 52, "voxglue": {"loss": 1.215000}},
    }
    comparisons, md = build_comparison_table(spec_60, stage_reports)
    assert comparisons["dfnet3"]["winner"] == "v5_60ep_scratch"
    assert comparisons["dfnet3"]["delta_vs_v5_32ep_warm"] == pytest.approx(1.895000 - 1.900590)
    assert comparisons["general"]["winner"] == "v5_32ep_scratch"
    assert comparisons["general"]["delta_vs_v5_32ep_scratch"] == pytest.approx(1.215000 - 1.212663)
    assert "| **dfnet3** |" in md
    assert "| **general** |" in md
    assert "`v5_60ep_scratch`" in md
    assert "`v5_32ep_scratch`" in md


def test_ops_remote_agent_log_tail_pid_and_reassemble(tmp_path: Path) -> None:
    log_p = tmp_path / "train.log"
    off_p = tmp_path / "train.offset"
    pid_p = tmp_path / "train.pid"

    assert read_pid_file(pid_p) == -1
    assert not is_pid_alive(-1)
    pid_p.write_text(str(os.getpid()), encoding="utf-8")
    assert read_pid_file(pid_p) == os.getpid()
    assert is_pid_alive(os.getpid())

    log_p.write_text("line1\n[ep 01/60 S1] 41.2s | val=1.9500\n", encoding="utf-8")
    delta1 = tail_log_delta(log_p, off_p)
    assert "line1" in delta1 and "[ep 01/60 S1]" in delta1
    assert tail_log_delta(log_p, off_p) == ""

    with log_p.open("a", encoding="utf-8") as fh:
        fh.write("progress\r[ep 02/60 S1] 40.8s | val=1.9300\n")
    delta2 = tail_log_delta(log_p, off_p)
    assert "[ep 02/60 S1]" in delta2 and "line1" not in delta2
    assert extract_latest_status_line(log_p) == "[ep 02/60 S1] 40.8s | val=1.9300"

    # Log truncation resets offset cleanly to 0
    log_p.write_text("fresh\n", encoding="utf-8")
    assert tail_log_delta(log_p, off_p) == "fresh\n"

    # Chunk reassembly success + corruption detection
    payload = b"0123456789abcdef" * 1024
    expected_sha = hashlib.sha256(payload).hexdigest()
    p0 = tmp_path / "blob.p000"
    p1 = tmp_path / "blob.p001"
    p0.write_bytes(payload[:5000])
    p1.write_bytes(payload[5000:])
    dst = tmp_path / "out" / "blob.bin"
    got_sha = reassemble_chunks(dst, [p0, p1], len(payload), expected_sha)
    assert got_sha == expected_sha
    assert dst.read_bytes() == payload
    assert not p0.exists() and not p1.exists()

    bad0 = tmp_path / "bad.p000"
    bad0.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="size mismatch"):
        reassemble_chunks(tmp_path / "out" / "bad.bin", [bad0], len(payload), expected_sha)


def test_ops_pack_source_deterministic_and_mirror_plan(tmp_path: Path) -> None:
    tar1 = tmp_path / "pack1.tar.gz"
    tar2 = tmp_path / "pack2.tar.gz"
    meta1 = pack_source_archive(REPO_ROOT, tar1)
    meta2 = pack_source_archive(REPO_ROOT, tar2)

    assert meta1["sha256"] == meta2["sha256"]
    assert meta1["size_bytes"] == meta2["size_bytes"]
    assert meta1["file_count"] == meta2["file_count"] > 10

    with tarfile.open(tar1, "r:gz") as tf:
        names = set(tf.getnames())
    assert "pyproject.toml" in names
    assert "src/voxglue/experiment.py" in names
    assert "src/voxglue/remote_agent.py" in names
    assert "src/voxglue/colab_ops.py" in names
    assert "configs/experiments/v5_60ep_scratch.yaml" in names
    assert not any("__pycache__" in n or ".git/" in n or n.endswith(".pyc") for n in names)

    spec_60 = ExperimentSpec.from_yaml(EXPERIMENTS_DIR / "v5_60ep_scratch.yaml")
    plan_running = build_mirror_plan(spec_60, tmp_path / "mirror", include_reports=False)
    assert len(plan_running) == 8
    assert plan_running[0][1] == tmp_path / "mirror" / "ckpt_mirror" / "dfnet3_v5_60ep" / "latest.pt"

    plan_done = build_mirror_plan(spec_60, tmp_path / "mirror", include_reports=True)
    assert len(plan_done) == 10
    assert plan_done[-2][1] == tmp_path / "mirror" / "eval" / "v5_60ep_issue8_benchmark.json"
    assert plan_done[-1][1] == tmp_path / "mirror" / "eval" / "v5_60ep_issue8_benchmark.md"

    probe_code = build_remote_probe_invocation(spec_60)
    assert "voxglue.remote_agent" in probe_code
    assert "/content/pipeline_v5_60ep.log" in probe_code
    assert "/content/ALL_DONE_V5_60EP" in probe_code
    assert probe_code
    assert resolve_colab_bin("/custom/bin/colab") == "/custom/bin/colab"


def test_stage2_microcal_command_dynamic_baselines_and_queue_wait(tmp_path: Path) -> None:
    import json

    init_df = tmp_path / "df_s1.pt"
    init_df.write_bytes(b"ckpt")
    paths = RuntimePaths(
        repo_dir=REPO_ROOT,
        corpus_dir=tmp_path / "corpus",
        local_corpus_dir=tmp_path / "local_corpus",
        runs_dir=tmp_path / "runs",
        work_root=tmp_path / "work",
        drive_runs_dir=None,
        report_out_dir=tmp_path / "out",
    )
    (paths.local_corpus_dir).mkdir(parents=True)
    spec_yaml = tmp_path / "mc.yaml"
    spec_yaml.write_text(
        f"""
experiment_id: mc_test
title: Microcal Test
remote_prefix: pipe_mc
done_flag: /tmp/done_mc
report_prefix: rep_mc
stages:
  - name: dfnet3_mc
    profile: dfnet3
    config_relpath: configs/voxglue_v5_dfnet3.yaml
    epochs: 0
    stage2_epochs: 3
    stage2_lr: 0.000012
    stage2_reset_optimizer: true
    stage2_repeats: 1
    stage2_replay_ratio: 0.55
    ema_decay: 0.998
    init_weights_candidates:
      - {init_df}
baselines:
  - name: v5_48ep_s1_only
    metric: stage1_best
    from_runs:
      dfnet3: dfnet3_v5_60ep
  - name: v5_60ep_12s2
    metric: best
    from_runs:
      dfnet3: dfnet3_v5_60ep
""",
        encoding="utf-8",
    )
    spec = ExperimentSpec.from_yaml(spec_yaml)
    cmd = build_train_v3_command(spec.stages[0], paths)
    assert cmd[cmd.index("--epochs") + 1] == "0"
    assert cmd[cmd.index("--stage2-epochs") + 1] == "3"
    assert cmd[cmd.index("--stage2-lr") + 1] == "1.2e-05"
    assert "--stage2-reset-optimizer" in cmd
    assert cmd[cmd.index("--stage2-repeats") + 1] == "1"
    assert cmd[cmd.index("--stage2-replay-ratio") + 1] == "0.55"

    sib_dir = paths.runs_dir / "dfnet3_v5_60ep"
    sib_dir.mkdir(parents=True)
    (sib_dir / "history.json").write_text(
        json.dumps(
            [
                {"epoch": 42, "stage": "stage1_joint_moe", "val": {"loss": 1.893627}},
                {"epoch": 49, "stage": "stage2_true_polish", "val": {"loss": 1.891120}},
            ]
        ),
        encoding="utf-8",
    )
    (sib_dir / "benchmark_issue8.json").write_text(
        json.dumps({"voxglue": {"loss": 1.891120}}),
        encoding="utf-8",
    )
    resolved = resolve_dynamic_baselines(spec.baselines, paths)
    assert resolved[0].losses["dfnet3"] == pytest.approx(1.893627)
    assert resolved[1].losses["dfnet3"] == pytest.approx(1.891120)

    # Passive local wait (zero colab calls)
    f1 = tmp_path / "bench.json"
    polls = {"n": 0}

    def _sleep(_s: float) -> None:
        polls["n"] += 1
        if polls["n"] == 2:
            f1.write_text('{"ok": true, "padding": "1234567890"}', encoding="utf-8")

    ok = wait_for_local_files([f1], poll_sec=0.01, upstream_pid=1234, sleep_fn=_sleep, pid_alive_fn=lambda _p: True, logger=lambda _m: None)
    assert ok is True
    assert polls["n"] == 2

    q_args = build_colab_arg_parser().parse_args(
        [
            "queue-and-watch",
            "--session",
            "voxglue",
            "--spec",
            str(spec_yaml),
            "--mirror-dir",
            str(tmp_path),
            "--wait-for-file",
            str(f1),
            "--retire-local-pid",
            "1234",
            "--exit-on-complete",
        ]
    )
    assert q_args.exit_on_complete is True
    assert q_args.retire_local_pid == 1234
    assert q_args.wait_for_file == [str(f1)]


def test_diff_vox_console_compiled_time_domain_parity_and_grad() -> None:
    import torch

    from voxglue.config import VoxGlueConfig
    from voxglue.dsp import DiffVoxConsole

    cfg = VoxGlueConfig.from_yaml(REPO_ROOT / "configs" / "voxglue_v5_general.yaml")
    console_eager = DiffVoxConsole(cfg, compile_time_domain=False)
    console_comp = DiffVoxConsole(cfg, compile_time_domain=True)

    n_samples = 24_000  # 0.5s @ 48 kHz
    t_frames = 25
    t_eq = 5
    for bsz in (3, 2):
        gen = torch.Generator().manual_seed(100 + bsz)
        v_in = torch.randn(bsz, n_samples, generator=gen) * 0.2
        bgm = torch.randn(bsz, 2, n_samples, generator=gen) * 0.2
        r_e = (torch.randn(bsz, t_frames, 1, generator=gen) * 2.0).requires_grad_(True)
        e_e = (torch.randn(bsz, t_eq, len(cfg.bands.vocal_eq_centers_hz), generator=gen) * 1.5).requires_grad_(True)
        c_e = (torch.rand(bsz, t_frames, len(cfg.bands.bgm_mid_cut_centers_hz), generator=gen) * 1.5).requires_grad_(True)
        g_e = (torch.randn(bsz, cfg.model.num_global_params, generator=gen) * 0.4).requires_grad_(True)

        r_c = r_e.detach().clone().requires_grad_(True)
        e_c = e_e.detach().clone().requires_grad_(True)
        c_c = c_e.detach().clone().requires_grad_(True)
        g_c = g_e.detach().clone().requires_grad_(True)

        mix_e, vw_e, bg_e = console_eager(v_in, bgm, r_e, e_e, c_e, g_e)
        mix_c, vw_c, bg_c = console_comp(v_in, bgm, r_c, e_c, c_c, g_c)

        assert float((mix_e - mix_c).abs().max().item()) < 1e-4
        assert float((vw_e - vw_c).abs().max().item()) < 1e-4
        assert float((bg_e - bg_c).abs().max().item()) < 1e-4

        loss_e = mix_e.square().mean() + 0.5 * vw_e.square().mean() + 0.25 * bg_e.square().mean()
        loss_c = mix_c.square().mean() + 0.5 * vw_c.square().mean() + 0.25 * bg_c.square().mean()
        loss_e.backward()
        loss_c.backward()

        for ge, gc_t in ((r_e.grad, r_c.grad), (e_e.grad, e_c.grad), (c_e.grad, c_c.grad), (g_e.grad, g_c.grad)):
            assert ge is not None and gc_t is not None
            assert torch.isfinite(gc_t).all()
            assert float((ge - gc_t).abs().max().item()) < 1e-4


def test_gpu_side_int16_unpack_and_varispeed_parity(tmp_path: Path) -> None:
    import torch
    from torch.utils.data import DataLoader

    from voxglue.corpus_v3 import VoxGlueV3ShardDataset, _float_to_i16
    from voxglue.degradation import unpack_audio_batch_on_device

    n_win = 16_000
    target_n = 12_000
    gen = torch.Generator().manual_seed(77)

    # 3 windows covering true_stem, pseudo_stereo (mix_i16 popped in compaction), and general stereo clean
    def _rand_i16(*shape: int) -> torch.Tensor:
        return _float_to_i16(torch.randn(*shape, generator=gen) * 0.35)

    w_true = {
        "track_uid": "musdb/t0",
        "is_true_stem": 1,
        "source_tier": "true_stem",
        "mix_i16": _rand_i16(2, n_win),
        "bgm_i16": _rand_i16(2, n_win),
        "voc_clean_i16": _rand_i16(2, n_win),
        "voc_df3_i16": _rand_i16(n_win),
    }
    w_pstereo = {
        "track_uid": "pseudo/p0",
        "is_true_stem": 0,
        "source_tier": "pseudo_stereo",
        "mix_i16": _rand_i16(2, n_win),
        "bgm_i16": _rand_i16(2, n_win),
        "voc_clean_i16": _rand_i16(2, n_win),
        "voc_df3_i16": _rand_i16(n_win),
    }
    w_sfx = {
        "track_uid": "gtsinger/g0",
        "is_true_stem": 0,
        "source_tier": "studio_fx",
        "mix_i16": _rand_i16(2, n_win),
        "bgm_i16": _rand_i16(2, n_win),
        "voc_clean_i16": _rand_i16(2, n_win),
        "voc_raw_dry_i16": _rand_i16(n_win),
        "voc_df3_i16": _rand_i16(n_win),
    }
    shard_path = tmp_path / "shard_0000.pt"
    torch.save({"windows": [w_true, w_pstereo, w_sfx]}, shard_path)

    ds_i16 = VoxGlueV3ShardDataset(
        [shard_path],
        vocal_profile="general",
        target_samples=n_win,
        varispeed_semitones=0.0,
        deterministic=True,
        defer_varispeed_to_device=True,
        defer_stem_derivation=True,
    )
    ds_f32 = VoxGlueV3ShardDataset(
        [shard_path],
        vocal_profile="general",
        target_samples=n_win,
        varispeed_semitones=0.0,
        deterministic=True,
        defer_varispeed_to_device=False,
    )
    batch_i16 = next(iter(DataLoader(ds_i16, batch_size=3, shuffle=False)))
    batch_f32 = next(iter(DataLoader(ds_f32, batch_size=3, shuffle=False)))

    assert batch_i16["vocal_mono"].dtype == torch.int16
    assert batch_i16["vocal_stereo"].dtype == torch.int16
    assert batch_i16["bgm_stereo"].dtype == torch.int16
    assert batch_i16["mix_stereo"].dtype == torch.int16
    assert batch_i16["derive_voc_mono"].tolist() == [True, True, False]
    assert batch_i16["derive_mix"].tolist() == [False, True, False]

    dev = torch.device("cpu")
    vm, vt, bg, mx = unpack_audio_batch_on_device(
        batch_i16,
        dev,
        max_semitones=0.0,
        target_samples=n_win,
        deterministic=True,
        gpu_varispeed=True,
    )
    assert vm.dtype == torch.float32 and vm.shape == (3, n_win)
    # Within 1 int16 LSB (~3.1e-5) for stereo-to-mono fold & clamped int16 sum
    assert float((vm - batch_f32["vocal_mono"]).abs().max().item()) < 5e-5
    assert float((vt - batch_f32["vocal_stereo"]).abs().max().item()) < 1e-6
    assert float((bg - batch_f32["bgm_stereo"]).abs().max().item()) < 1e-6
    assert float((mx - batch_f32["mix_stereo"]).abs().max().item()) < 5e-5

    # Also verify non-deterministic int16-gather varispeed resampling
    ds_train = VoxGlueV3ShardDataset(
        [shard_path],
        vocal_profile="general",
        target_samples=target_n,
        varispeed_semitones=1.5,
        deterministic=False,
        defer_varispeed_to_device=True,
        defer_stem_derivation=True,
    )
    b_tr = next(iter(DataLoader(ds_train, batch_size=3, shuffle=False)))
    vm2, vt2, bg2, mx2 = unpack_audio_batch_on_device(
        b_tr,
        dev,
        max_semitones=1.5,
        target_samples=target_n,
        deterministic=False,
        gpu_varispeed=True,
        rng=torch.Generator().manual_seed(99),
    )
    for t_out in (vm2, vt2, bg2, mx2):
        assert t_out.dtype == torch.float32
        assert t_out.shape[-1] == target_n
        assert torch.isfinite(t_out).all()


def test_compute_max_cached_shards_g4_full_ram_and_bounded_fallback() -> None:
    """Verify post-compaction RAM cache sizing fits 149 G4 shards while staying bounded on smaller VMs."""
    import os

    from voxglue.remote_agent import is_pgrp_alive
    from voxglue.train_v3 import compute_max_cached_shards

    shard_bytes = [int(146.4 * (1024.0**3) / 149)] * 149

    # G4 general profile: caches all 149 shards even at 121.3 GiB or 165.0 GiB MemAvailable
    mc_121, tot_gb, eff_gb = compute_max_cached_shards(shard_bytes, 121.3, "general")
    assert mc_121 == 149
    assert abs(tot_gb - 146.4) < 0.2
    assert eff_gb < 100.0

    mc_165, _, _ = compute_max_cached_shards(shard_bytes, 165.0, "general")
    assert mc_165 == 149

    # G4 dfnet3 profile at full MemAvailable caches all 149 shards
    mc_df3, _, _ = compute_max_cached_shards(shard_bytes, 165.0, "dfnet3")
    assert mc_df3 == 149

    # Smaller 78 GiB host safely caps below 149 shards to prevent OOM
    mc_small, _, _ = compute_max_cached_shards(shard_bytes, 78.0, "general")
    assert 4 <= mc_small < 149

    # Process-group liveness check works on current pgrp and returns False on invalid pgid
    assert is_pgrp_alive(os.getpgrp()) is True
    assert is_pgrp_alive(-1) is False


