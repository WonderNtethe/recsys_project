Packaging and building a Windows executable (PyInstaller)
=============================================

This repository contains RecBole-based models and inference code. The minimal
runner `run_model.py` is provided at the project root and calls `src/inference.py`.

Recommended workflow (Windows, PowerShell):

1) Create and activate a Python virtual environment and install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pyinstaller
```

2) Prepare the model files you want to distribute. Put checkpoints (for example
`saved_models/sasrec_yoochoose_full.pt`) inside `saved_models/` or a known path.

3) Build a one-folder executable (recommended for large libs like PyTorch):

```powershell
pyinstaller --noconfirm --clean --add-data "saved_models;saved_models" --log-level=INFO --onedir run_model.py
```

Notes:
- `--add-data` uses `;` as separator on Windows. The example bundles the whole
  `saved_models` folder into the distribution directory.
- For a single-file build (`--onefile`) expect a large executable and longer
  startup times; some native libraries may require additional hooks.

4) After the build, the folder `dist\run_model` will contain the executable.
   Run it like this:

```powershell
.\dist\run_model\run_model.exe --model-file saved_models\sasrec_yoochoose_full.pt
```

Troubleshooting & tips
- If imports fail at runtime (missing modules), add them explicitly to the
  PyInstaller command using `--hidden-import <module>`.
- RecBole and PyTorch can be large; prefer `--onedir` so that shared libraries
  remain separate rather than embedded in a single exe.
- Test the runner with `python run_model.py --model-file ...` before packaging.

Docker (cross-platform, recommended for "run anywhere")
------------------------------------------------------
If you want a cross-platform artifact that runs on any machine with Docker,
build the provided `Dockerfile`. This packages the Python runtime and
dependencies into a container image. The image will be large due to PyTorch.

Example (PowerShell):

```powershell
docker build -t recsys-runner .
docker run --rm recsys-runner --model-file saved_models\sasrec_yoochoose_full.pt
```

Notes:
- Docker requires Docker Engine installed on the target machine. If Docker
  is not acceptable, distribute the `dist\\run_model` folder (one-folder) or
  produce a `--onefile` exe (Windows only) using PyInstaller.
- The Dockerfile uses a slim Python base and installs deps via pip. If you
  need GPU support, use an official CUDA-enabled base image and install the
  matching PyTorch CUDA wheel.

Security
- Do not distribute private datasets or keys. Verify licenses for third-party
  libraries before redistributing.
