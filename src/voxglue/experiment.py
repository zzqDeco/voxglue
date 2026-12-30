# SPDX-License-Identifier: Apache-2.0
"""Declarative, resumable multi-stage experiment orchestrator for VoxGlue.

Replaces ad-hoc per-experiment Python runner scripts with typed YAML manifests
(`configs/experiments/*.yaml`), deterministic `voxglue.train_v3` invocations,
atomic Drive artifact mirroring, and multi-baseline Issue #8 comparison reports.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

DEFAULT_EVAL_SEED = 20261224


@dataclass(frozen=True)
class BaselineRef:
    """Reference Issue #8 loss numbers for a historical or sibling model baseline."""

    name: str
    losses: dict[str, float] = field(default_factory=dict)
    from_runs: dict[str, str] = field(default_factory=dict)
    metric: str = "best"


@dataclass(frozen=True)
class StageSpec:
    """Single training + evaluation stage within an experiment."""

    name: str
    profile: str
    config_relpath: str
    epochs: int
    stage2_epochs: int = 0
    max_draws_per_epoch: int = 20350
    ema_decay: float | None = None
    lr: float | None = None
    new_params_lr_mult: float | None = None
    init_weights_candidates: tuple[str, ...] = ()
    stage2_repeats: int | None = None
    stage2_replay_ratio: float | None = None
    stage2_lr: float | None = None
    stage2_reset_optimizer: bool = False


@dataclass(frozen=True)
class ExperimentSpec:
    """Complete declarative experiment specification loaded from YAML."""

    experiment_id: str
    title: str
    remote_prefix: str
    done_flag: str
    report_prefix: str
    stages: tuple[StageSpec, ...]
    baselines: tuple[BaselineRef, ...] = ()
    eval_batch_size: int = 8
    eval_seed: int = DEFAULT_EVAL_SEED
    eval_num_previews: int = 4
    run_level_sweep: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentSpec:
        spec_path = Path(path)
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Experiment spec must be a YAML mapping: {spec_path}")

        def _req_str(key: str) -> str:
            val = raw.get(key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Missing or empty required string field '{key}' in {spec_path}")
            return val.strip()

        experiment_id = _req_str("experiment_id")
        title = _req_str("title")
        remote_prefix = _req_str("remote_prefix")
        done_flag = _req_str("done_flag")
        report_prefix = _req_str("report_prefix")

        raw_stages = raw.get("stages")
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ValueError(f"Experiment spec must define a non-empty 'stages' list: {spec_path}")

        stages: list[StageSpec] = []
        seen_names: set[str] = set()
        for idx, item in enumerate(raw_stages):
            if not isinstance(item, dict):
                raise ValueError(f"Stage #{idx} must be a mapping in {spec_path}")
            s_name = str(item.get("name", "")).strip()
            s_profile = str(item.get("profile", "")).strip()
            s_cfg = str(item.get("config_relpath", "")).strip()
            if not s_name or not s_profile or not s_cfg:
                raise ValueError(
                    f"Stage #{idx} requires non-empty 'name', 'profile', and 'config_relpath' in {spec_path}"
                )
            if s_name in seen_names:
                raise ValueError(f"Duplicate stage name '{s_name}' in {spec_path}")
            seen_names.add(s_name)

            epochs = int(item.get("epochs", 0))
            stage2_epochs = int(item.get("stage2_epochs", 0))
            max_draws = int(item.get("max_draws_per_epoch", 20350))
            raw_cands = item.get("init_weights_candidates") or ()
            if not isinstance(raw_cands, (list, tuple)):
                raise ValueError(f"Stage '{s_name}' init_weights_candidates must be a list")
            init_cands = tuple(str(c) for c in raw_cands if str(c).strip())

            if epochs < 0:
                raise ValueError(f"Stage '{s_name}' must have epochs >= 0, got {epochs}")
            if epochs < 1 and (stage2_epochs < 1 or not init_cands):
                raise ValueError(
                    f"Stage '{s_name}' must have epochs >= 1 (or stage2_epochs >= 1 with init_weights_candidates), got {epochs}"
                )
            if stage2_epochs < 0:
                raise ValueError(f"Stage '{s_name}' must have stage2_epochs >= 0, got {stage2_epochs}")
            if max_draws < 1:
                raise ValueError(f"Stage '{s_name}' must have max_draws_per_epoch >= 1, got {max_draws}")

            stages.append(
                StageSpec(
                    name=s_name,
                    profile=s_profile,
                    config_relpath=s_cfg,
                    epochs=epochs,
                    stage2_epochs=stage2_epochs,
                    max_draws_per_epoch=max_draws,
                    ema_decay=float(item["ema_decay"]) if item.get("ema_decay") is not None else None,
                    lr=float(item["lr"]) if item.get("lr") is not None else None,
                    new_params_lr_mult=(
                        float(item["new_params_lr_mult"])
                        if item.get("new_params_lr_mult") is not None
                        else None
                    ),
                    init_weights_candidates=init_cands,
                    stage2_repeats=(
                        int(item["stage2_repeats"]) if item.get("stage2_repeats") is not None else None
                    ),
                    stage2_replay_ratio=(
                        float(item["stage2_replay_ratio"])
                        if item.get("stage2_replay_ratio") is not None
                        else None
                    ),
                    stage2_lr=(
                        float(item["stage2_lr"]) if item.get("stage2_lr") is not None else None
                    ),
                    stage2_reset_optimizer=bool(item.get("stage2_reset_optimizer", False)),
                )
            )

        raw_baselines = raw.get("baselines") or []
        if not isinstance(raw_baselines, list):
            raise ValueError(f"'baselines' must be a list in {spec_path}")
        baselines: list[BaselineRef] = []
        for b_idx, b_item in enumerate(raw_baselines):
            if not isinstance(b_item, dict):
                raise ValueError(f"Baseline #{b_idx} must be a mapping in {spec_path}")
            b_name = str(b_item.get("name", "")).strip()
            b_losses = b_item.get("losses") or {}
            b_from_runs = b_item.get("from_runs") or {}
            b_metric = str(b_item.get("metric", "best")).strip() or "best"
            if (
                not b_name
                or not isinstance(b_losses, dict)
                or not isinstance(b_from_runs, dict)
                or (not b_losses and not b_from_runs)
            ):
                raise ValueError(
                    f"Baseline #{b_idx} requires non-empty 'name' and at least one of 'losses' or 'from_runs'"
                )
            baselines.append(
                BaselineRef(
                    name=b_name,
                    losses={str(k): float(v) for k, v in b_losses.items()},
                    from_runs={str(k): str(v) for k, v in b_from_runs.items()},
                    metric=b_metric,
                )
            )

        return cls(
            experiment_id=experiment_id,
            title=title,
            remote_prefix=remote_prefix,
            done_flag=done_flag,
            report_prefix=report_prefix,
            stages=tuple(stages),
            baselines=tuple(baselines),
            eval_batch_size=int(raw.get("eval_batch_size", 8)),
            eval_seed=int(raw.get("eval_seed", DEFAULT_EVAL_SEED)),
            eval_num_previews=int(raw.get("eval_num_previews", 4)),
            run_level_sweep=bool(raw.get("run_level_sweep", True)),
        )


@dataclass(frozen=True)
class RuntimePaths:
    """Filesystem layout used when executing an experiment."""

    repo_dir: Path = field(default_factory=lambda: Path("/content/voxglue"))
    corpus_dir: Path = field(default_factory=lambda: Path("/content/drive/MyDrive/VoxGlue/corpus_v3"))
    local_corpus_dir: Path = field(default_factory=lambda: Path("/content/corpus_v3"))
    runs_dir: Path = field(default_factory=lambda: Path("/content/local_runs"))
    work_root: Path = field(default_factory=lambda: Path("/content"))
    drive_runs_dir: Path | None = field(default_factory=lambda: Path("/content/drive/MyDrive/VoxGlue/runs"))
    report_out_dir: Path = field(default_factory=lambda: Path("/content"))

    def stage_save_dir(self, stage_name: str) -> Path:
        return self.runs_dir / stage_name

    def stage_work_dir(self, stage_name: str) -> Path:
        return self.work_root / f"work_{stage_name}"


def atomic_copy(src: Path, dst: Path) -> None:
    """Atomically copies `src` to `dst` using a sibling `.tmp` file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def resolve_corpus_dir(corpus_dir: Path, local_corpus_dir: Path) -> Path:
    """Prefers primary corpus directory when its `shards/` directory exists; else falls back locally."""
    return corpus_dir if (corpus_dir / "shards").is_dir() else local_corpus_dir


def resolve_init_weights(candidates: tuple[str, ...]) -> Path | None:
    """Returns the first existing checkpoint from `candidates`, or `None` if no candidates were configured."""
    if not candidates:
        return None
    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return p
    joined = ", ".join(candidates)
    raise FileNotFoundError(f"None of the configured init_weights_candidates exist: {joined}")


def should_skip_completed_stage(
    stage_index: int,
    stages: tuple[StageSpec, ...],
    paths: RuntimePaths,
) -> bool:
    """Returns True if `stages[stage_index]` already produced `best.pt` and a later stage has started."""
    if stage_index < 0 or stage_index >= len(stages) - 1:
        return False
    cur_best = paths.stage_save_dir(stages[stage_index].name) / "best.pt"
    if not cur_best.is_file():
        return False
    for later in stages[stage_index + 1 :]:
        if (paths.stage_work_dir(later.name) / "latest.pt").is_file() or (
            paths.stage_save_dir(later.name) / "latest.pt"
        ).is_file():
            return True
    return False


def build_train_v3_command(
    stage: StageSpec,
    paths: RuntimePaths,
    *,
    python_executable: str = sys.executable,
    device: str = "cuda",
    amp: bool = True,
    auto_batch: bool = True,
    resume: bool = True,
    export_on_finish: bool = True,
) -> list[str]:
    """Constructs the deterministic `voxglue.train_v3` command line for a stage."""
    cfg_path = Path(stage.config_relpath)
    if not cfg_path.is_absolute():
        cfg_path = paths.repo_dir / cfg_path
    corpus_src = resolve_corpus_dir(paths.corpus_dir, paths.local_corpus_dir)

    cmd: list[str] = [
        python_executable,
        "-u",
        "-m",
        "voxglue.train_v3",
        "--config",
        str(cfg_path),
        "--corpus-dir",
        str(corpus_src),
        "--local-corpus-dir",
        str(paths.local_corpus_dir),
        "--save-dir",
        str(paths.stage_save_dir(stage.name)),
        "--local-work-dir",
        str(paths.stage_work_dir(stage.name)),
        "--epochs",
        str(stage.epochs),
        "--stage2-epochs",
        str(stage.stage2_epochs),
        "--max-draws-per-epoch",
        str(stage.max_draws_per_epoch),
        "--device",
        device,
    ]
    if stage.ema_decay is not None:
        cmd.extend(["--ema-decay", str(stage.ema_decay)])
    if stage.lr is not None:
        cmd.extend(["--lr", str(stage.lr)])
    if stage.new_params_lr_mult is not None:
        cmd.extend(["--new-params-lr-mult", str(stage.new_params_lr_mult)])
    if stage.stage2_repeats is not None:
        cmd.extend(["--stage2-repeats", str(stage.stage2_repeats)])
    if stage.stage2_replay_ratio is not None:
        cmd.extend(["--stage2-replay-ratio", str(stage.stage2_replay_ratio)])
    if stage.stage2_lr is not None:
        cmd.extend(["--stage2-lr", str(stage.stage2_lr)])
    if stage.stage2_reset_optimizer:
        cmd.append("--stage2-reset-optimizer")
    init_path = resolve_init_weights(stage.init_weights_candidates)
    if init_path is not None:
        cmd.extend(["--init-weights", str(init_path)])
    if amp:
        cmd.append("--amp")
    if auto_batch:
        cmd.append("--auto-batch")
    if resume:
        cmd.append("--resume")
    if export_on_finish:
        cmd.append("--export-on-finish")
    return cmd


def _extract_val_loss(entry: dict[str, Any]) -> float | None:
    val = entry.get("val")
    if isinstance(val, dict) and "loss" in val:
        return float(val["loss"])
    if "val_loss" in entry:
        return float(entry["val_loss"])
    return None


def summarize_training_history(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Extracts telemetry milestones from a `history.json` list, ignoring `epoch=0` for trained optima."""
    ep0_val: float | None = None
    best_s1_ep: int | None = None
    best_s1_val: float | None = None
    best_ep: int | None = None
    best_val: float | None = None
    final_val: float | None = None
    trained_count = 0

    for entry in history:
        ep = int(entry.get("epoch", -1))
        v_loss = _extract_val_loss(entry)
        if v_loss is None:
            continue
        if ep == 0:
            ep0_val = v_loss
            continue
        if ep < 1:
            continue
        trained_count += 1
        final_val = v_loss
        if best_val is None or v_loss < best_val:
            best_val = v_loss
            best_ep = ep
        st_norm = str(entry.get("stage", "")).strip().lower()
        in_stage2 = bool(entry.get("in_stage2", False)) or st_norm == "s2" or st_norm.startswith("stage2")
        if not in_stage2 and (best_s1_val is None or v_loss < best_s1_val):
            best_s1_val = v_loss
            best_s1_ep = ep

    return {
        "num_epochs": trained_count,
        "ep0_val_loss": round(ep0_val, 6) if ep0_val is not None else None,
        "best_s1_epoch": best_s1_ep,
        "best_s1_val_loss": round(best_s1_val, 6) if best_s1_val is not None else None,
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 6) if best_val is not None else None,
        "final_val_loss": round(final_val, 6) if final_val is not None else None,
    }


def _slugify_key(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()


def resolve_dynamic_baselines(
    baselines: tuple[BaselineRef, ...],
    paths: RuntimePaths,
    current_histories: dict[str, dict[str, Any]] | None = None,
) -> tuple[BaselineRef, ...]:
    """Populates `BaselineRef.losses` from sibling run benchmark/history files when `from_runs` is set."""
    search_roots = [paths.runs_dir]
    if paths.drive_runs_dir is not None:
        search_roots.append(paths.drive_runs_dir)
    cur_hist = current_histories or {}

    resolved: list[BaselineRef] = []
    for b in baselines:
        if not b.from_runs:
            resolved.append(b)
            continue
        merged = dict(b.losses)
        for profile, run_name in b.from_runs.items():
            found_val: float | None = None
            if b.metric == "stage1_best":
                h_cur = cur_hist.get(run_name)
                if isinstance(h_cur, dict):
                    cand = h_cur.get("best_s1_val_loss")
                    if cand is None:
                        cand = h_cur.get("ep0_val_loss")
                    if cand is not None:
                        found_val = float(cand)
            if found_val is None:
                for root in search_roots:
                    run_dir = root / run_name
                    if b.metric == "stage1_best":
                        hp = run_dir / "history.json"
                        if hp.is_file():
                            try:
                                summ = summarize_training_history(json.loads(hp.read_text(encoding="utf-8")))
                                cand = summ.get("best_s1_val_loss")
                                if cand is None:
                                    cand = summ.get("ep0_val_loss")
                                if cand is not None:
                                    found_val = float(cand)
                                    break
                            except Exception:
                                pass
                    else:
                        bp = run_dir / "benchmark_issue8.json"
                        if bp.is_file():
                            try:
                                data = json.loads(bp.read_text(encoding="utf-8"))
                                found_val = float(data["voxglue"]["loss"])
                                break
                            except Exception:
                                pass
                        hp = run_dir / "history.json"
                        if hp.is_file():
                            try:
                                summ = summarize_training_history(json.loads(hp.read_text(encoding="utf-8")))
                                if summ.get("best_val_loss") is not None:
                                    found_val = float(summ["best_val_loss"])
                                    break
                            except Exception:
                                pass
            if found_val is not None:
                merged[profile] = found_val
        resolved.append(replace(b, losses=merged))
    return tuple(resolved)


def build_comparison_table(
    spec: ExperimentSpec,
    stage_reports: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], str]:
    """Computes structured deltas + a Markdown comparison table across all baselines."""
    comparisons: dict[str, dict[str, Any]] = {}
    baseline_names = [b.name for b in spec.baselines]

    header_cols = ["Profile", f"`{spec.experiment_id}` Loss ↓", "Best Ep"]
    header_cols.extend([f"vs `{name}`" for name in baseline_names])
    header_cols.append("Winner")
    align_cols = ["---", "---:", "---:"] + ["---:"] * len(baseline_names) + ["---"]

    lines = [
        f"# {spec.title} — Comparison Summary",
        "",
        "| " + " | ".join(header_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]

    for stage in spec.stages:
        rep = stage_reports.get(stage.name) or stage_reports.get(stage.profile)
        if rep is None:
            continue
        loss_cur = float(rep["voxglue"]["loss"])
        ckpt_ep = int(rep.get("checkpoint_epoch", -1))

        row_dict: dict[str, Any] = {
            "run_name": stage.name,
            "checkpoint_epoch": ckpt_ep,
            "loss": round(loss_cur, 6),
            "baselines": {},
        }
        cands: list[tuple[str, float]] = [(spec.experiment_id, loss_cur)]
        row_cells = [f"**{stage.profile}**", f"`{loss_cur:.6f}`", str(ckpt_ep)]

        for b in spec.baselines:
            if stage.profile in b.losses:
                b_loss = float(b.losses[stage.profile])
                delta = round(loss_cur - b_loss, 6)
                cands.append((b.name, b_loss))
                row_dict["baselines"][b.name] = {"loss": b_loss, "delta": delta}
                slug = _slugify_key(b.name)
                row_dict[f"{slug}_loss"] = b_loss
                row_dict[f"delta_vs_{slug}"] = delta
                row_cells.append(f"{delta:+.6f}")
            else:
                row_cells.append("-")

        winner = min(cands, key=lambda kv: kv[1])[0]
        row_dict["winner"] = winner
        row_cells.append(f"**`{winner}`**")
        comparisons[stage.profile] = row_dict
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")
    return comparisons, "\n".join(lines)


def _mirror_stage_artifacts_to_drive(stage: StageSpec, paths: RuntimePaths) -> None:
    if paths.drive_runs_dir is None or not paths.drive_runs_dir.parent.is_dir():
        return
    save_dir = paths.stage_save_dir(stage.name)
    try:
        for fn in ("best.pt", "best_stage1.pt", "history.json", "config_used.yaml", "val_anchors.json"):
            src_f = save_dir / fn
            if src_f.is_file():
                atomic_copy(src_f, paths.drive_runs_dir / stage.name / fn)
        print(f"[experiment] Mirrored {stage.name} artifacts to {paths.drive_runs_dir / stage.name}", flush=True)
    except Exception as exc:
        print(f"[experiment] WARNING: Drive mirror failed for {stage.name}: {exc}", flush=True)


def run_experiment(
    spec: ExperimentSpec,
    paths: RuntimePaths,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Executes all stages of `spec`, evaluates Issue #8 benchmarks, and writes completion outputs."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(paths.repo_dir / "src")
    env["PYTHONUNBUFFERED"] = "1"
    paths.runs_dir.mkdir(parents=True, exist_ok=True)
    paths.report_out_dir.mkdir(parents=True, exist_ok=True)

    corpus_src = resolve_corpus_dir(paths.corpus_dir, paths.local_corpus_dir)
    print(f"[experiment] id         : {spec.experiment_id} ({spec.title})", flush=True)
    print(f"[experiment] corpus_src : {corpus_src}", flush=True)

    t_all = time.perf_counter()
    for idx, stage in enumerate(spec.stages):
        save_dir = paths.stage_save_dir(stage.name)
        work_dir = paths.stage_work_dir(stage.name)
        save_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        if should_skip_completed_stage(idx, spec.stages, paths):
            print(
                f"[experiment] Stage '{stage.name}' already completed before resume; skipping to later stage",
                flush=True,
            )
            continue

        print(
            f"\n[experiment] === Stage Training ({stage.epochs} S1 + {stage.stage2_epochs} S2): {stage.name} ===",
            flush=True,
        )
        t_stage = time.perf_counter()
        cmd = build_train_v3_command(stage, paths, device=device)
        res = subprocess.run(cmd, env=env, cwd=str(paths.repo_dir), check=False)
        if res.returncode != 0:
            raise SystemExit(f"[experiment] FAILED stage '{stage.name}' with rc={res.returncode}")
        print(
            f"[experiment] Completed {stage.name} in {(time.perf_counter() - t_stage) / 60.0:.2f} min",
            flush=True,
        )
        _mirror_stage_artifacts_to_drive(stage, paths)

    from voxglue.benchmark import evaluate_checkpoint_benchmark, format_benchmark_markdown

    val_shard = paths.local_corpus_dir / "val_gold_musdb18hq.pt"
    if not val_shard.is_file():
        val_shard = corpus_src / "val_gold_musdb18hq.pt"

    reports: list[dict[str, Any]] = []
    stage_report_map: dict[str, dict[str, Any]] = {}
    history_summaries: dict[str, dict[str, Any]] = {}

    for stage in spec.stages:
        save_dir = paths.stage_save_dir(stage.name)
        ckpt_best = save_dir / "best.pt"
        if not ckpt_best.is_file():
            continue
        cfg_used = save_dir / "config_used.yaml"
        if not cfg_used.is_file():
            cfg_used = paths.repo_dir / stage.config_relpath

        hist_path = save_dir / "history.json"
        if hist_path.is_file():
            try:
                history_summaries[stage.name] = summarize_training_history(
                    json.loads(hist_path.read_text(encoding="utf-8"))
                )
            except Exception:
                pass

        print(f"\n[bench] === Evaluating {stage.name} ({ckpt_best}) ===", flush=True)
        rep = evaluate_checkpoint_benchmark(
            config_path=cfg_used,
            checkpoint_path=ckpt_best,
            val_shard_path=val_shard,
            device_str=device,
            batch_size=spec.eval_batch_size,
            seed=spec.eval_seed,
            run_level_sweep=spec.run_level_sweep,
            preview_dir=save_dir / "previews_issue8",
            num_previews=spec.eval_num_previews,
        )
        rep["run_name"] = stage.name
        reports.append(rep)
        stage_report_map[stage.name] = rep
        (save_dir / "val_anchors.json").write_text(
            json.dumps(rep["val_anchors"], indent=2) + "\n", encoding="utf-8"
        )
        (save_dir / "benchmark_issue8.json").write_text(
            json.dumps(rep, indent=2) + "\n", encoding="utf-8"
        )
        (save_dir / "benchmark_issue8.md").write_text(
            format_benchmark_markdown(rep), encoding="utf-8"
        )

    resolved_baselines = resolve_dynamic_baselines(spec.baselines, paths, history_summaries)
    eval_spec = replace(spec, baselines=resolved_baselines)
    comparisons, summary_md = build_comparison_table(eval_spec, stage_report_map)
    combined_md = summary_md + "\n" + format_benchmark_markdown(reports) if reports else summary_md

    payload: dict[str, Any] = {
        "experiment_id": spec.experiment_id,
        "title": spec.title,
        "reports": reports,
        "vs_baselines": comparisons,
        "history_summaries": history_summaries,
    }
    out_json = paths.report_out_dir / f"{spec.report_prefix}.json"
    out_md = paths.report_out_dir / f"{spec.report_prefix}.md"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(combined_md, encoding="utf-8")
    print(combined_md, flush=True)

    if paths.drive_runs_dir is not None and paths.drive_runs_dir.parent.is_dir():
        try:
            atomic_copy(out_json, paths.drive_runs_dir / out_json.name)
            atomic_copy(out_md, paths.drive_runs_dir / out_md.name)
            print(f"[experiment] Mirrored benchmark reports to {paths.drive_runs_dir}", flush=True)
        except Exception as exc:
            print(f"[experiment] WARNING: Drive benchmark mirror failed: {exc}", flush=True)

    print(
        f"\n[experiment] === ALL STAGES COMPLETE ({spec.experiment_id}) in "
        f"{(time.perf_counter() - t_all) / 60.0:.2f} min ===",
        flush=True,
    )
    done_path = Path(spec.done_flag)
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done_path.write_text("done\n", encoding="utf-8")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a declarative VoxGlue multi-stage experiment")
    parser.add_argument("--spec", type=str, required=True, help="Path to experiment YAML manifest")
    parser.add_argument("--repo-dir", type=str, default="/content/voxglue")
    parser.add_argument("--corpus-dir", type=str, default="/content/drive/MyDrive/VoxGlue/corpus_v3")
    parser.add_argument("--local-corpus-dir", type=str, default="/content/corpus_v3")
    parser.add_argument("--runs-dir", type=str, default="/content/local_runs")
    parser.add_argument("--work-root", type=str, default="/content")
    parser.add_argument("--drive-runs-dir", type=str, default="/content/drive/MyDrive/VoxGlue/runs")
    parser.add_argument("--no-drive-mirror", action="store_true")
    parser.add_argument("--report-out-dir", type=str, default="/content")
    parser.add_argument("--device", type=str, default="cuda")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    spec = ExperimentSpec.from_yaml(args.spec)
    paths = RuntimePaths(
        repo_dir=Path(args.repo_dir),
        corpus_dir=Path(args.corpus_dir),
        local_corpus_dir=Path(args.local_corpus_dir),
        runs_dir=Path(args.runs_dir),
        work_root=Path(args.work_root),
        drive_runs_dir=None if args.no_drive_mirror else Path(args.drive_runs_dir),
        report_out_dir=Path(args.report_out_dir),
    )
    run_experiment(spec, paths, device=args.device)


if __name__ == "__main__":
    main()
