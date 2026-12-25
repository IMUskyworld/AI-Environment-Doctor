# AI Environment Doctor（envdoctor）

[English](./README.md) | [简体中文](./README.zh-CN.md)

[![CI](https://github.com/IMUskyworld/AI-Environment-Doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/IMUskyworld/AI-Environment-Doctor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

**"Can this AI project run on my machine?" — answered with evidence, not guesses.**

envdoctor scans a GitHub repository (or local project) for dependencies, Python constraints, CUDA hints, and its ML stack; probes your machine (GPU / driver / interpreters / toolchain / uv / conda); produces per-check verdicts backed by a source-attributed rule base; and finally **actually creates a throwaway environment in the system temp directory, installs the dependencies, and runs import smoke tests and a minimal model** — telling you whether it runs, what's missing, and what to fix first.

```bash
envdoctor doctor https://github.com/xxx/yyy
```

**Supported platform: Windows 10/11 x64** (the project is only polished and tested for Windows; the code itself is not hard-bound to Windows and also runs under WSL2/Linux, but that is best-effort and outside official support and CI coverage).

Built for **Windows + NVIDIA + PyTorch + uv/conda + CUDA** workflows.

| Principle | How it works |
| --- | --- |
| Verdicts backed by evidence | Every conclusion carries `evidence` (scan / probe / matrix / rule / log) and a fix action; insufficient evidence yields `unknown`, never a pretend `runs` |
| Real execution | Throwaway venv → real install → import smoke → device check → minimal model forward/backward; every step has checkpoints and raw logs |
| Leaves your environment untouched | Verification happens in the system temp directory and is deleted by default; package-set fingerprints are compared before and after (`user-env-unchanged`) |
| Informed consent | Installing third-party dependencies runs their build scripts — interactive confirmation by default; `--yes` skips the prompt, `--no-verify` does static analysis only |
| Auditable knowledge base | CUDA ↔ minimum driver matrix, compatibility rules, and package-level CUDA requirements live in JSON data files with source links; updating data needs no code changes |

## Quick start

```powershell
# Run from source (development & trial; editable install breaks under CJK paths, see DEVELOPMENT.md §24)
git clone https://github.com/IMUskyworld/AI-Environment-Doctor.git
cd AI-Environment-Doctor
uv venv --python 3.11
uv pip install typer pydantic rich packaging psutil jinja2 httpx pyyaml nvidia-ml-py   # slow PyPI? set UV_DEFAULT_INDEX=<mirror>
.venv\Scripts\activate
python scripts/envdoctor_dev.py doctor /path/to/project
```

Installed into an **ASCII path**, the `envdoctor` command works directly:

```powershell
uv tool install .        # or: pipx install . / pip install .
envdoctor doctor https://github.com/xxx/yyy
```

> Real verification requires [`uv`](https://docs.astral.sh/uv/) (to create the throwaway environment).
> Without `uv`, envdoctor states this explicitly and performs static analysis only — it never pretends to have run anything.

## Usage

```bash
envdoctor doctor  <target>              # Full pipeline: scan → probe → analyze → [confirm] → verify → report
envdoctor doctor  <target> --no-verify  # Static analysis only (zero installs, zero execution)
envdoctor doctor  <target> --yes        # Skip confirmation (CI / batch); non-TTY without --yes explicitly skips verification
envdoctor analyze <target>              # Detailed verdicts (installs nothing)
envdoctor scan    <target>              # Project profile
envdoctor probe                         # Machine profile
envdoctor web                           # Web console (browser UI, see below)
envdoctor version                       # Version info
```

**Interface language**: Chinese (`zh`) by default. Switch to English with `--lang en` (global or subcommand), `ENVDOCTOR_LANG=en`, `language = "en"` in `envdoctor.toml`, or the 中文/English selector in the Web console (`?lang=en` also works); CLI output, reports (`<html lang>` included), and web API responses follow the selected language.

Common options: `--python 3.12` selects the verification interpreter; `--index-url` overrides the package index; `--extra-index-url` adds extra indexes; `--smoke-cmd "pytest -q"` appends a smoke command (run inside the **target project root** using the throwaway environment); `--timeout` sets the install timeout (defaults to 600s, automatically raised to 1800s for CUDA/PyTorch projects when unspecified); `--keep-env` keeps the temporary environment; `--json` / `--html` write extra report copies; `--config <path>` selects a config file; `--explain` appends an optional AI explanation (off by default).

### GPU/CUDA honesty rule

For projects that declare a hard GPU requirement (`flash-attn`, `xformers`, `+cuXXX` pins, etc.) or an explicit CUDA runtime, `runs` requires **both** `torch.cuda.is_available() == True` in the `device` checkpoint **and** a minimal model forward/backward actually executed on the `cuda` device. Falling back to CPU is marked `FAIL` — a GPU visible to `nvidia-smi` is never enough when the framework itself cannot use CUDA (e.g. driver/runtime mismatch or masked `CUDA_VISIBLE_DEVICES`).

**Exit codes** (`doctor`): `0` can run (`runs`) · `1` cannot run (`cannot_run`) · `2` insufficient evidence (`unknown`) · `3` internal error · `130` interrupted.

## Web console

```bash
envdoctor web            # Default http://127.0.0.1:8765, opens the browser automatically
envdoctor web --port 9000 --no-open
```

In the browser: enter a target (local path or git URL) → **scan and analyze** → inspect verdicts and expandable evidence chains → tick informed consent to run **real verification** (same `build_plan` / `VerifyRunner` pipeline as the CLI: throwaway venv → install → import smoke → device check → minimal model), with live logs and shared `report.json` / `report.html` run directories.

Security boundaries (stricter than the CLI):

- Binds to `127.0.0.1` by default; a one-time session token is generated per launch and required on every request.
- `Host` must be a loopback address (anti-DNS-rebinding); state-changing requests must be genuinely same-origin — exact `(scheme, host, port)` match, not arbitrary loopback ports.
- `run_id` is strictly format-checked and resolved inside `.envdoctor/runs` (no path traversal, no symlink escape).
- Real verification requires explicit consent, matching the CLI's confirmation gate.
- Non-loopback access requires `--allow-remote` (prints an explicit warning; use at your own risk).

## Sample output

```
❌ CANNOT RUN
Blocked verdict: project requires a GPU, but no NVIDIA GPU was detected

Verdicts
State       │ Aspect  │ Verdict
✗ BLOCKED   │ gpu     │ Project requires a GPU, but no NVIDIA GPU was detected
            │         │ GPU-only dependencies (xformers/flash-attn/nvidia-*/+cuXXX); CPU is not a substitute
✓ OK        │ deps    │ CUDA wheel index configured
– N/A       │ python  │ No Python version requirement declared
```

Alongside a self-contained `report.html` (works offline, no external assets) and machine-readable `report.json`, all stored under `.envdoctor/runs/<run-id>/`.

## How it works

```
TARGET ──▶ scan   ──▶ Project profile: deps / Python constraint / ML stack / CUDA hints
MACHINE ──▶ probe  ──▶ Machine profile: GPU / driver / interpreters / toolchain
              │
              ▼
         compat (rule engine + knowledge base) ──▶ verdicts: ok / warn / blocked / unknown / na
              │
              ▼
         Confirmation gate (interactive [y/N]; --yes for non-TTY; --no-verify skips entirely)
              │
              ▼
         verify (throwaway venv in system temp dir)
              │  venv → install → imports → device → minimal-model → smoke-cmd → cleanup
              ▼
         report: console + report.json + report.html
```

**Data-driven knowledge base** (update knowledge without changing code):

| File | Contents |
| --- | --- |
| `src/envdoctor/compat/data/cuda_driver_matrix.json` | CUDA 11.8 ~ 13.0 ↔ minimum drivers (Windows / Linux), taken from official NVIDIA release notes |
| `src/envdoctor/compat/data/compatibility_rules.json` | Ecosystem pitfalls (TF / JAX / flash-attn / bitsandbytes / triton / xformers / deepspeed / vLLM / apex / NumPy 2 ABI / cuDNN major…), each with official sources |
| `src/envdoctor/compat/data/package_cuda_requirements.json` | CUDA runtimes pinned by package builds (e.g. onnxruntime-gpu 1.21+ → CUDA 12.8) |

Driver probing supports both classic `nvidia-smi` banners (`Driver Version:` / `CUDA Version:`) and newer 610+ driver banners (`KMD Version:` / `CUDA UMD Version:`), with `driver_version` from `--query-gpu` CSV as a fallback.

Adding a rule only requires editing JSON plus one test — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Security boundaries (please read)

- `verify` executes third-party build scripts (PEP 517 / setup.py); isolation is a "throwaway venv", **not** a sandbox. Only run it on projects you trust — use `--no-verify` when unsure.
- envdoctor never modifies your real environments: no global installs, no PATH changes, no touching conda base.
- Verification child processes inherit a **minimal environment allowlist** (system paths, temp dirs, caches, proxy settings, `CUDA_VISIBLE_DEVICES`) — `*_KEY` / `*_TOKEN` / `*_SECRET` / `*_PASSWORD` variables are not passed to build scripts. Logs and checkpoint details redact URL credentials (`user:pass@`), token query parameters, and common token formats.
- `--explain` only sends a redacted digest (home directory, username, and hostname replaced by placeholders; environment variables and file contents are never uploaded) and is off by default.
- No telemetry; network access only happens during `git clone`, index reachability prechecks, real installs, and `--explain`.
- See [SECURITY.md](SECURITY.md) for details.

## Development

```powershell
uv venv --python 3.11
uv pip install -e ".[dev]"   # ASCII path; for CJK paths run from source via scripts/envdoctor_dev.py or PYTHONPATH=src;tests
.venv\Scripts\activate
python -m pytest -q -m "not gpu"                          # Unit + non-GPU integration tests
python -m pytest -q -m gpu                                # Real-GPU tests (auto-skipped on machines without an NVIDIA GPU)
$env:ENVDOCTOR_TEST_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"; python -m pytest -q -m network   # Real install test
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check.ps1   # Full quality gate
```

- Acceptance audit: `python scripts/verify_mvp.py` checks the definition of done in `DEVELOPMENT.md §22` item by item.
- Overhead benchmark: `python scripts/bench_overhead.py` compares against performance targets.
- Specification: [DEVELOPMENT.md](DEVELOPMENT.md) (product definition, data contracts, security model, test strategy).
- Decision records: [docs/adr/](docs/adr/).
- Feedback: [Issues](https://github.com/IMUskyworld/AI-Environment-Doctor/issues) · Changelog: [CHANGELOG.md](CHANGELOG.md)

## Directory layout

```
src/envdoctor/
├── domain/    Pydantic data models & enums (scan/probe/verdict/checkpoint/report)
├── scan/      Target resolution, ecosystem file parsers, ML stack & CUDA hint detection
├── probe/     nvidia-smi / NVML / interpreter / toolchain probing
├── compat/    Verdict engine + knowledge base (matrix and rules are JSON data files)
├── verify/    Verification plan, throwaway venv, install, smoke scripts, cleanup
├── report/    Console rendering, JSON / self-contained HTML reports
├── explain/   Optional LLM explanation layer (redacted)
├── web/       Web console (stdlib HTTP server + single-page UI, zero extra dependencies)
└── cli/       Typer command wiring, exit code mapping, interrupt handling
```

## License

MIT
