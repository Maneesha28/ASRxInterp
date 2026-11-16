"""Run metadata, acceptance-test bookkeeping and stage reports.

Every stage collects AcceptanceResult objects; `Report.finish()` writes
outputs/reports/stage_N/<run_name>/report.md and returns a process exit code:
  0  all tests and gates passed
  2  an acceptance test or gate failed (ground rule 6: stop and report)
  3  projected compute exceeds the budget line (ground rule 8: ask first)
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import PKG_ROOT, Config

EXIT_OK, EXIT_FAIL, EXIT_BUDGET = 0, 2, 3

_LIBS = ["torch", "transformers", "tokenizers", "jiwer", "numpy", "pandas", "pyarrow",
         "sklearn", "scipy", "statsmodels", "wordfreq", "praatio", "soundfile", "matplotlib"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def library_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in _LIBS:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            out[name] = "not installed"
    try:
        import torch
        out["cuda"] = str(torch.version.cuda)
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:  # noqa: BLE001
        pass
    return out


def git_state() -> dict[str, Any]:
    def run(*args):
        return subprocess.run(["git", *args], cwd=PKG_ROOT, capture_output=True, text=True)

    head = run("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"commit": "NO-COMMIT", "dirty": True,
                "note": "repository has no commits; results are not tied to a commit"}
    dirty = run("status", "--porcelain").stdout.strip()
    diff_hash = hashlib.sha1(run("diff", "HEAD").stdout.encode()).hexdigest()[:12] if dirty else None
    return {"commit": head.stdout.strip(), "dirty": bool(dirty), "diff_sha1": diff_hash}


def run_metadata(cfg: Config) -> dict[str, Any]:
    return {
        "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "seed": cfg.get("seed"),
        "config_path": cfg.get("_config_path"),
        "git": git_state(),
        "versions": library_versions(),
    }


@dataclass
class AcceptanceResult:
    name: str
    passed: bool | None  # None = not applicable / not run
    detail: str = ""
    kind: str = "test"  # test | gate | info
    blocking: bool = True


@dataclass
class Report:
    stage: str
    cfg: Config
    title: str = ""
    results: list[AcceptanceResult] = field(default_factory=list)
    sections: list[tuple[str, str]] = field(default_factory=list)
    deviations: list[str] = field(default_factory=list)
    budget_exceeded: bool = False

    @property
    def dir(self) -> Path:
        d = self.cfg.paths.reports / f"stage_{self.stage}" / self.cfg["run_name"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def check(self, name: str, passed: bool | None, detail: str = "", kind: str = "test",
              blocking: bool = True) -> bool:
        """Record a test. Non-blocking results (e.g. gate G1, whose failure changes the
        downstream score rather than stopping the run) are reported but do not fail the stage."""
        detail = " ".join(str(detail).split())
        self.results.append(AcceptanceResult(name, None if passed is None else bool(passed), detail, kind, blocking))
        status = {True: "PASS", False: "FAIL", None: "N/A"}[None if passed is None else bool(passed)]
        print(f"[{self.stage}] {kind.upper()} {name}: {status} {detail}", flush=True)
        return bool(passed) if passed is not None else True

    def add(self, heading: str, body: str) -> None:
        self.sections.append((heading, body))

    def add_table(self, heading: str, df, max_rows: int = 200, note: str = "") -> None:
        try:
            md = df.head(max_rows).to_markdown(index=False)
        except Exception:  # tabulate not installed
            md = "```\n" + df.head(max_rows).to_string(index=False) + "\n```"
        if len(df) > max_rows:
            md += f"\n\n({len(df) - max_rows} more rows in the parquet/CSV file)"
        self.add(heading, (note + "\n\n" if note else "") + md)

    def deviation(self, text: str) -> None:
        self.deviations.append(text)
        print(f"[{self.stage}] DEVIATION: {text}", flush=True)

    @property
    def failed(self) -> list[AcceptanceResult]:
        return [r for r in self.results if r.passed is False and r.blocking]

    def finish(self) -> int:
        meta = run_metadata(self.cfg)
        lines = [f"# Stage {self.stage} report: {self.title or self.cfg['run_name']}", ""]
        lines += [f"- Run: `{self.cfg['run_name']}`  model: `{self.cfg['model']}`  corpora: "
                  f"`{', '.join(self.cfg['corpora'])}`",
                  f"- Time (UTC): {meta['time_utc']}  host: {meta['host']}  SLURM job: {meta['slurm_job_id']}",
                  f"- Git: `{meta['git'].get('commit')}` dirty={meta['git'].get('dirty')} "
                  f"{meta['git'].get('note', '')}",
                  f"- Seed: {meta['seed']}", ""]
        lines += ["## Acceptance tests and gates", "", "| Kind | Name | Result | Detail |", "| --- | --- | --- | --- |"]
        for r in self.results:
            res = {True: "PASS", False: "**FAIL**" if r.blocking else "**NO** (non-blocking)", None: "n/a"}[r.passed]
            lines.append(f"| {r.kind} | {r.name} | {res} | {r.detail.replace('|', '/')} |")
        if not self.results:
            lines.append("| - | - | - | none recorded |")
        lines += ["", "## Deviations from the plan", ""]
        lines += [f"- {d}" for d in self.deviations] or ["- None."]
        for heading, body in self.sections:
            lines += ["", f"## {heading}", "", body]
        cfg_dump = {k: v for k, v in self.cfg.items() if not k.startswith("_")}
        lines += ["", "## Config", "", "```json", json.dumps(cfg_dump, indent=2, default=str), "```",
                  "", "## Library versions", "", "```json", json.dumps(meta["versions"], indent=2), "```", ""]
        out = self.dir / "report.md"
        tmp = out.with_suffix(".md.tmp")
        tmp.write_text("\n".join(lines))
        tmp.replace(out)
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(f"[{self.stage}] report written to {out}", flush=True)
        if self.budget_exceeded:
            return EXIT_BUDGET
        if self.failed:
            print(f"[{self.stage}] STOP: {len(self.failed)} failed test(s)/gate(s): "
                  + ", ".join(r.name for r in self.failed), flush=True)
            return EXIT_FAIL
        return EXIT_OK
