"""Phase 2, step 1: can this laptop load what the models need? Changes nothing."""
import importlib
import shutil


def main():
    ok = True
    for name in ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes",
                 "torchxrayvision"):
        try:
            print(f"{name}: {importlib.import_module(name).__version__}")
        except Exception as e:         # a blocked DLL raises OSError, not ImportError
            ok = False
            print(f"{name}: FAILED {type(e).__name__}: {e}")
    if ok:
        import torch
        ok = torch.cuda.is_available()
        print("GPU:", torch.cuda.get_device_name(0) if ok else "not visible to torch")
        if ok:
            import bitsandbytes as bnb
            layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16).to("cuda")
            ok = bool(torch.isfinite(layer(torch.ones(1, 64, device="cuda"))).all())
            print("4-bit layer runs:", ok)
            print("free video memory, GB:", round(torch.cuda.mem_get_info()[0] / 1e9, 2))
    print("free disk, GB:", round(shutil.disk_usage(".").free / 1e9))
    print("RESULT:", "ready" if ok else "not ready")


if __name__ == "__main__":
    main()
