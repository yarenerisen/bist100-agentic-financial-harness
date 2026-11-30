"""Builds the submission package: submission.json (manifest) + adapter, training data, RAG file, traces, report and
the full source code of the committed version, with a SHA-256 for every file.

Run from bist_llm/ on a clean, committed tree:
    python -m release.build_submission --adapter <adapter folder> --out <empty output folder>

Layout of the package:
    submission.json        manifest: base model, adapter hash, data, hyperparameters, RAG, traces, source code, provenance
    SHA256SUMS.txt         checksum of every file (shasum -a 256 -c SHA256SUMS.txt)
    README.md, REPORT.md
    adapter/               LoRA adapter only (safetensors + config + tokenizer files)
    training_data/         train/val/test JSONL, hyperparameters (training_report.json), system prompt, labeling rules
    release/               execution traces (5 scenarios, TR + EN), live-style check, knowledge base (RAG), questions
    code/                  the repository at code_commit (git archive): tools, harness, scripts, data
"""
import argparse, hashlib, io, json, shutil, subprocess, sys, tarfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # bist_llm/
REPO = ROOT.parent
SKIP = {".DS_Store", "Thumbs.db"}
ADAPTER_FILES = ["adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json",
                 "chat_template.jinja", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"]
CODE_SUFFIXES = {".py", ".sh", ".ipynb", ".txt", ".toml"}


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def entry(out, rel, **extra):
    p = out / rel
    d = {"path": rel, "sha256": sha(p), "bytes": p.stat().st_size}
    d.update(extra)
    return d


def jsonl_count(p):
    return sum(1 for line in open(p) if line.strip())


def copy(src, out, rel):
    dst = out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="LoRA adapter folder (adapter_model.safetensors + adapter_config.json)")
    ap.add_argument("--out", required=True, help="output folder (must not exist or be empty)")
    ap.add_argument("--allow-dirty", action="store_true", help="build from a tree with uncommitted changes (test only)")
    a = ap.parse_args()

    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not a.allow_dirty:
        sys.exit("uncommitted changes: commit first (the package must match code_commit), or pass --allow-dirty for a test")
    out, ad = Path(a.out).expanduser().resolve(), Path(a.adapter).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    # the committed source tree, exactly as in git
    raw = subprocess.run(["git", "archive", "--format=tar", commit], cwd=REPO, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        try:
            tf.extractall(out / "code", filter="data")
        except TypeError:          # Python < 3.10.12 has no extraction filters; the archive is our own git tree
            tf.extractall(out / "code")
    code = out / "code"
    base = json.loads((code / "bist_llm/release/manifest.json").read_text())

    # adapter: must be the adapter the manifest and the traces were made with
    for f in ADAPTER_FILES:
        if (ad / f).exists():
            copy(ad / f, out, f"adapter/{f}")
    ad_sha = sha(out / "adapter/adapter_model.safetensors")
    traces_file = code / "bist_llm/release/execution_traces.json"
    traces = json.loads(traces_file.read_text())
    expected = {base["model_weights"]["adapter"]["sha256"], traces["model"].get("adapter_sha256")}
    if expected != {ad_sha}:
        sys.exit(f"adapter SHA-256 {ad_sha} does not match the manifest/traces {expected}")

    # data, RAG, traces, report (copied from the committed tree)
    td = {n: copy(code / f"bist_llm/training/{n}", out, f"training_data/{n}")
          for n in ("train.jsonl", "val.jsonl", "test.jsonl", "test_ext.jsonl", "prompts.py", "labeling_rules.md")}
    td["training_report.json"] = copy(code / "bist_llm/release/training_report.json", out, "training_data/training_report.json")
    rel = {n: copy(code / f"bist_llm/release/{n}", out, f"release/{n}")
           for n in ("execution_traces.json", "live_check_questions.json", "live_check_traces.json",
                     "knowledge_base.json", "scenario_questions.json")}
    copy(code / "docs/REPORT.md", out, "REPORT.md")
    report = json.loads((out / td["training_report.json"]).read_text())

    # provenance: which code produced the traces, and which source files changed since then
    def changed_since(c):
        return [f for f in git("diff", "--name-only", c, commit, "--", "bist_llm").splitlines() if f.endswith(".py")]
    live = json.loads((out / rel["live_check_traces.json"]).read_text())
    trace_commits = sorted({t.get("code_version", "") for t in traces["traces"] + live["traces"]} - {""})
    provenance = {c[:12]: {"used_by": [n for n, d in (("execution_traces.json", traces), ("live_check_traces.json", live))
                                       if any(t.get("code_version") == c for t in d["traces"])],
                           "python_files_changed_up_to_code_commit": changed_since(c)} for c in trace_commits}

    code_files = sorted(p for p in code.rglob("*") if p.is_file() and p.suffix in CODE_SUFFIXES and p.name not in SKIP)
    m = {
        "project": base["project"],
        "repository": base["repository"],
        "code_commit": commit + ("-dirty" if dirty else ""),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "analysis_date": base["analysis_date"],
        "base_model": base["base_model"],
        "model_weights": {"type": "LoRA adapter only", "format": "safetensors",
                          "adapter": entry(out, "adapter/adapter_model.safetensors"),
                          "adapter_config": entry(out, "adapter/adapter_config.json"),
                          "lora": base["model_weights"]["lora"],
                          "other_files": [entry(out, f"adapter/{f}") for f in ADAPTER_FILES[2:] if (out / "adapter" / f).exists()]},
        "fine_tuning": {"train": entry(out, td["train.jsonl"], examples=jsonl_count(out / td["train.jsonl"])),
                        "validation": entry(out, td["val.jsonl"], examples=jsonl_count(out / td["val.jsonl"])),
                        "test": entry(out, td["test.jsonl"], examples=jsonl_count(out / td["test.jsonl"])),
                        "extended_test": entry(out, td["test_ext.jsonl"], examples=jsonl_count(out / td["test_ext.jsonl"])),
                        "config_and_hyperparameters": entry(out, td["training_report.json"]),
                        "hyperparameters": report.get("hyperparameters"),
                        "system_prompt": entry(out, td["prompts.py"]),
                        "labeling_rules": entry(out, td["labeling_rules.md"]),
                        "generator": entry(out, "code/bist_llm/training/generate_dataset.py"),
                        "note": base["fine_tuning"].get("note")},
        "rag": {"knowledge_base": entry(out, rel["knowledge_base.json"]), "retrieval": base["rag"]["retrieval"]},
        "execution_traces": entry(out, rel["execution_traces.json"], scenarios=traces.get("n"),
                                  model=traces.get("model"), summary=traces.get("summary")),
        "live_style_check": {"questions": entry(out, rel["live_check_questions.json"]),
                             "traces": entry(out, rel["live_check_traces.json"])},
        "scenario_questions": entry(out, rel["scenario_questions.json"]),
        "report": entry(out, "REPORT.md"),
        "source_code": {"root": "code/", "commit": commit,
                        "files": [entry(out, str(p.relative_to(out))) for p in code_files],
                        "entry_points": {**base["source_code"]["entry_points"],
                                         "terminal_demo": "HF_HUB_OFFLINE=1 python -m release.demo --model <adapter>",
                                         "web_ui": "HF_HUB_OFFLINE=1 streamlit run release/ui.py -- --model <adapter>"},
                        "run_from": "code/bist_llm/"},
        "trace_provenance": provenance,
        "integrity": base["integrity"],
        "checksums": "SHA256SUMS.txt",
    }
    (out / "submission.json").write_text(json.dumps(m, ensure_ascii=False, indent=1, default=str))

    hp = report.get("hyperparameters") or {}
    (out / "README.md").write_text(f"""# BIST-Analyst v5: submission package

Manifest: `submission.json` (base model, adapter SHA-256, data, hyperparameters, RAG, traces, source code, provenance).
Checksums: `SHA256SUMS.txt` (check with `shasum -a 256 -c SHA256SUMS.txt`).

| Item | Location |
|---|---|
| Base model | {base['base_model']['name']}, revision {base['base_model']['revision']}, {base['base_model']['source']} |
| LoRA adapter (safetensors) | `adapter/adapter_model.safetensors`, SHA-256 `{ad_sha}` |
| Training data (JSONL) | `training_data/` train {m['fine_tuning']['train']['examples']}, val {m['fine_tuning']['validation']['examples']}, test {m['fine_tuning']['test']['examples']}, extended test {m['fine_tuning']['extended_test']['examples']} |
| Configuration and hyperparameters (JSON) | `training_data/training_report.json` ({hp.get('method', '')}, r={hp.get('lora_rank', '')}, lr={hp.get('learning_rate', '')}, epochs={hp.get('epochs', '')}) |
| RAG knowledge base (JSON) | `release/knowledge_base.json` |
| Execution traces, 5 scenarios TR + EN (JSON) | `release/execution_traces.json` |
| Live-style check, 20 questions (JSON) | `release/live_check_questions.json`, `release/live_check_traces.json` |
| Source code at commit `{commit[:12]}` | `code/` |
| Report | `REPORT.md` |

Run offline (NVIDIA GPU, about 6 GB), from `code/bist_llm/` after `pip install -r ../requirements.txt`:
```bash
HF_HUB_OFFLINE=1 python -m release.demo --model ../../adapter
HF_HUB_OFFLINE=1 streamlit run release/ui.py -- --model ../../adapter
HF_HUB_OFFLINE=1 python -m release.make_traces --backend hf --model ../../adapter --load-4bit
```
""")

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in SKIP and p.name != "SHA256SUMS.txt")
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files))
    size = sum(p.stat().st_size for p in files) / 1e6
    print(f"built {out}: {len(files)} files, {size:.0f} MB, code_commit {m['code_commit'][:12]}, adapter {ad_sha[:12]}")
    for c, v in provenance.items():
        print(f"  traces made with {c}: {', '.join(v['used_by'])}; python files changed since: {v['python_files_changed_up_to_code_commit'] or 'none'}")


if __name__ == "__main__":
    main()
