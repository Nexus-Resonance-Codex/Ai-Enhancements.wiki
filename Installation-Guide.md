# Installation Guide

Step-by-step installation of **`nrc-ai`** (pip name `nrc-ai`, version `0.1.0b1`)
on Windows, macOS, and Linux. The recommended path is an **editable install
from a repository clone**, which is also what the project's own
`docs/getting-started.md` prescribes.

**Prerequisites (all platforms)**

1. **Python 3.10 – 3.13.** `pyproject.toml` sets `requires-python = ">=3.10,<3.14"`,
   so Python 3.9 and older will be rejected by pip, and 3.14 is not yet supported.
   Check yours with `python3 --version` (Windows: `py --version`).
2. **Git** — for cloning the repository.
3. **pip** (recent; `pip install --upgrade pip` if `".[dev]"` extras syntax errors).
4. **PyTorch 2.2 or newer.** `nrc-ai` declares `torch>=2.2.0` as a hard dependency.
   Install the right wheel **before** installing the package (see CPU vs GPU below),
   so pip does not have to guess.

> **Why install PyTorch separately first?** `pip install -e .` will otherwise
> resolve `torch` from PyPI's default index, which can pull a large CUDA wheel
> on a CPU-only machine — or the wrong CUDA build on a GPU machine. Installing
> the exact wheel you want first keeps it pinned for the rest of the process.

---

## 1. Windows (PowerShell)

1. Install Python 3.10–3.13 from [python.org](https://www.python.org/downloads/)
   (tick **"Add python.exe to PATH"** during setup) and install
   [Git for Windows](https://git-scm.com/download/win).
2. Clone the repository and enter it:

   ```powershell
   git clone https://github.com/Nexus-Resonance-Codex/Ai-Enhancements.git
   cd Ai-Enhancements
   ```
3. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Upgrade pip and install PyTorch — **CPU build** (fine for exploration) or
   **CUDA build** (needs an NVIDIA GPU and a recent driver):

   ```powershell
   pip install --upgrade pip
   # CPU-only:
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   # GPU (CUDA 12.1 example — pick the cu* build matching your driver; see pytorch.org):
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```
5. Install the package (editable):

   ```powershell
   pip install -e .
   ```
   For development (tests, lint, type checks) install the dev extras instead:

   ```powershell
   pip install -e ".[dev]"
   ```
6. Verify the install (see §4).

> If PowerShell refuses to run `Activate.ps1`, run
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once,
> then retry step 3.

## 2. macOS

1. Install Python 3.10–3.13 (e.g. from python.org or `brew install python@3.12`)
   and Git (`xcode-select --install`, or `brew install git`).
2. Clone and enter the repo:

   ```bash
   git clone https://github.com/Nexus-Resonance-Codex/Ai-Enhancements.git
   cd Ai-Enhancements
   ```
3. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
4. Upgrade pip and install PyTorch. On macOS the default PyPI wheels are the
   correct CPU/Metal builds — no special index needed:

   ```bash
   pip install --upgrade pip
   pip install torch torchvision torchaudio
   ```
5. Install the package:

   ```bash
   pip install -e .
   ```
   Development install:

   ```bash
   pip install -e ".[dev]"
   ```
6. Verify the install (see §4).

## 3. Linux

1. Install Python 3.10–3.13, Git, and the venv module, e.g. on Debian/Ubuntu:

   ```bash
   sudo apt update && sudo apt install -y python3 python3-venv python3-pip git
   ```
2. Clone and enter the repo:

   ```bash
   git clone https://github.com/Nexus-Resonance-Codex/Ai-Enhancements.git
   cd Ai-Enhancements
   ```
3. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
4. Upgrade pip and install PyTorch — **CPU build** or **CUDA build**
   (CUDA 12.1 shown; pick the `cu*` build matching your driver from pytorch.org):

   ```bash
   pip install --upgrade pip
   # CPU-only:
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   # GPU (CUDA 12.1 example):
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```
5. Install the package:

   ```bash
   pip install -e .
   ```
   Development install:

   ```bash
   pip install -e ".[dev]"
   ```
6. Verify the install (see §4).

> **Alternative with `uv`:** the project's `CONTRIBUTING.md` recommends
> [`uv`](https://docs.astral.sh/uv/) — replace steps 3–5 with
> `uv venv`, `source .venv/bin/activate`, `uv pip install -e ".[dev]"`.

## 4. Verify the install

With the venv activated, run:

```bash
python -c "import nrc_ai; print(nrc_ai.__version__)"
```

Expected output:

```
0.1.0b1
```

Then confirm the full export surface imports cleanly:

```bash
python -c "import nrc_ai; print(len(nrc_ai.__all__))"
```

Expected output:

```
34
```

If both print without errors, you are done — head to the
[[Quickstart-Tutorial|Quickstart Tutorial]].

---

## 5. Common install failures

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'nrc_ai'` after cloning | Package never installed; `nrc_ai` lives under `src/` so it is not importable from the repo root | Run `pip install -e .` from the repo root with the venv active |
| pip refuses with `Requires-Python >=3.10,<3.14` | Python is 3.9 or older, or 3.14+ | Install Python 3.10–3.13 and recreate the venv with it |
| `torch.cuda.is_available()` is `False` on an NVIDIA machine | CPU wheel installed, or a CUDA wheel whose `cu*` build does not match the driver | Uninstall (`pip uninstall -y torch torchvision torchaudio`) and reinstall with the index URL matching your driver (`.../whl/cu121`, `.../whl/cu118`, …) |
| `pip install -e ".[dev]"` fails with a shell/extras syntax error | Old pip, or the shell splitting on the brackets | `pip install --upgrade pip`, and quote the extras: `".[dev]"` |
| `pip install -e .` downloads a huge GPU torch on a CPU-only machine | torch was not pre-installed, so pip resolved the default (CUDA) wheel | Install the CPU wheel first (`--index-url https://download.pytorch.org/whl/cpu`), then `pip install -e .` |
| `ImportError: DLL load failed` (Windows, torch import) | Mismatched Visual C++ runtime for the torch wheel | Install the latest Microsoft Visual C++ Redistributable and reinstall torch |
| `source: command not found` / venv won't activate (Windows) | Using `cmd.exe` or plain PowerShell syntax mismatch | In PowerShell: `.\.venv\Scripts\Activate.ps1`; in cmd: `.venv\Scripts\activate.bat` |
| Editable install succeeds but `import nrc_ai` finds an older copy | A different `nrc-ai` is installed in another environment/site-packages shadowing the editable one | Check `python -c "import nrc_ai; print(nrc_ai.__file__)"` — it should point inside your clone's `src/`; uninstall the shadow copy (`pip uninstall nrc-ai`) from the wrong environment |
