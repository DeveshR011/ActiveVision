"""Build the Windows application: ActiveVision.exe in a folder, with the deployment bundle beside it.

    py -3.14 packaging/build_exe.py                      ONNX Runtime, no PyTorch: dist/app/ActiveVision
    py -3.14 packaging/build_exe.py --runtime torch      PyTorch with CUDA: dist/app-cuda/ActiveVision

Run from the repository root after ``activevision export-bundle`` (and ``activevision export-onnx`` for the default).
The result is a folder, not a single file. The ONNX build runs on the CPU and is the small one; the PyTorch build uses
an NVIDIA GPU when there is one, and carries PyTorch's CUDA libraries, several gigabytes. Research-only packages are
left out of both, and the ONNX build also leaves out PyTorch, pandas and scikit-learn: its inspection path imports none
of them (``tests/test_deploy.py`` runs it with them blocked).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Imported only by research code paths the application never takes.
RESEARCH = ("diffusers", "transformers", "accelerate", "spandrel", "stable_baselines3", "sb3_contrib", "gymnasium",
            "tensorboard", "matplotlib", "sklearn", "scipy", "pytest", "IPython", "faiss", "pyarrow", "llvmlite",
            "numba", "polars", "sentry_sdk")
RUNTIMES = {
    "onnx": {"bundle": "outputs/deploy/cad3_g5_onnx", "dist": "dist/app",
             "excluded": (*RESEARCH, "torch", "torchvision", "torchaudio", "timm", "pandas", "onnx", "onnxscript",
                          "sympy", "networkx", "triton", "torch_geometric", "torchmetrics", "joblib", "yaml")},
    "torch": {"bundle": "outputs/deploy/cad3_g5", "dist": "dist/app-cuda", "excluded": (*RESEARCH, "onnxruntime")},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", choices=RUNTIMES, default="onnx")
    parser.add_argument("--bundle", type=Path, help="default: the runtime's export location")
    args = parser.parse_args(argv)
    chosen = RUNTIMES[args.runtime]
    bundle_path = args.bundle or ROOT / chosen["bundle"]
    sys.path.insert(0, str(ROOT / "src"))
    from activevision.deploy import bundle as bundles
    loaded = bundles.load(bundle_path)  # refuse to package a bundle that does not verify
    if loaded.manifest.get("runtime", "torch") != args.runtime:
        raise SystemExit(f"{bundle_path} is a {loaded.manifest.get('runtime', 'torch')} bundle, not {args.runtime}")
    dist, work = ROOT / chosen["dist"], ROOT / "build/pyinstaller" / args.runtime
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--name", "ActiveVision",
               "--distpath", str(dist), "--workpath", str(work), "--specpath", str(work), "--paths", str(ROOT / "src")]
    for name in chosen["excluded"]:
        command += ["--exclude-module", name]
    subprocess.run([*command, str(ROOT / "packaging/activevision_gui.py")], check=True, cwd=ROOT)
    shutil.copytree(bundle_path, dist / "ActiveVision" / "bundle")
    bundles.load(dist / "ActiveVision" / "bundle")
    print(f"Built {dist / 'ActiveVision' / 'ActiveVision.exe'} ({args.runtime})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
