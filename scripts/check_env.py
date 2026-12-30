"""
Environment check: Python, PyTorch, CUDA, GPU, and required packages.
Run from project root:  python scripts/check_env.py
"""
import importlib
import platform
import sys

REQUIRED = [
    ("numpy", "numpy"), ("pandas", "pandas"), ("PIL", "pillow"),
    ("cv2", "opencv-python-headless"), ("albumentations", "albumentations"),
    ("sklearn", "scikit-learn"), ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"), ("yaml", "pyyaml"), ("tqdm", "tqdm"),
    ("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("fastapi", "fastapi"),
]


def main() -> int:
    ok = True
    print(f"Python      : {sys.version.split()[0]}  ({platform.system()} {platform.release()})")
    if sys.version_info < (3, 10):
        print("  [FAIL] Python 3.10+ required (3.11 recommended)")
        ok = False

    try:
        import torch
        import torchvision
        print(f"torch       : {torch.__version__}")
        print(f"torchvision : {torchvision.__version__}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram = props.total_memory / 1024**3
            print(f"CUDA        : {torch.version.cuda}  | cuDNN {torch.backends.cudnn.version()}")
            print(f"GPU         : {props.name}  | {vram:.1f} GB VRAM")
            x = torch.randn(512, 512, device="cuda")
            _ = (x @ x).sum().item()
            print("  [OK] GPU matmul test passed")
            if vram < 3.5:
                print("  [NOTE] <4 GB VRAM: keep batch_size 16-32 and use AMP in training")
        else:
            print("  [WARN] CUDA NOT available -> training will run on CPU (very slow).")
            if "+cpu" in torch.__version__ or torch.version.cuda is None:
                print("         You installed the CPU wheel. Reinstall torch using the CUDA")
                print("         command from https://pytorch.org/get-started/locally/")
            else:
                print("         CUDA wheel present but no GPU visible: update NVIDIA driver.")
            ok = False
    except ImportError:
        print("  [FAIL] torch/torchvision not installed (install CUDA build first)")
        ok = False

    print("-" * 60)
    for module, pip_name in REQUIRED:
        try:
            m = importlib.import_module(module)
            print(f"  [OK]   {pip_name:<24} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"  [MISS] {pip_name:<24} -> pip install -r requirements.txt")
            ok = False

    print("-" * 60)
    print("ENVIRONMENT READY" if ok else "FIX THE ITEMS ABOVE BEFORE CONTINUING")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
