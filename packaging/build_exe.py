"""Build the Windows application: dist/app/ActiveVision/ActiveVision.exe with the deployment bundle beside it.

    py -3.14 packaging/build_exe.py [--bundle outputs/deploy/cad3_g5]

Run from the repository root after ``activevision export-bundle``. The result is a folder, not a single file: PyTorch
with its CUDA libraries is larger than a Windows executable may be. Research-only packages are left out.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Imported only by research code paths the application never takes.
EXCLUDED = ("diffusers", "transformers", "accelerate", "spandrel", "stable_baselines3", "sb3_contrib", "gymnasium",
            "tensorboard", "matplotlib", "sklearn", "scipy", "pytest", "IPython", "faiss", "onnxruntime", "pyarrow",
            "llvmlite", "numba", "polars", "sentry_sdk")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=ROOT / "outputs/deploy/cad3_g5")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    from activevision.deploy import bundle as bundles
    bundles.load(args.bundle)  # refuse to package a bundle that does not verify
    dist, work = ROOT / "dist/app", ROOT / "build/pyinstaller"
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--name", "ActiveVision",
               "--distpath", str(dist), "--workpath", str(work), "--specpath", str(work), "--paths", str(ROOT / "src")]
    for name in EXCLUDED:
        command += ["--exclude-module", name]
    subprocess.run([*command, str(ROOT / "packaging/activevision_gui.py")], check=True, cwd=ROOT)
    shutil.copytree(args.bundle, dist / "ActiveVision" / "bundle")
    bundles.load(dist / "ActiveVision" / "bundle")
    print(f"Built {dist / 'ActiveVision' / 'ActiveVision.exe'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
