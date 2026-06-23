import sys, os, traceback, faulthandler

# Dump C-level crash info to a separate file
faulthandler.enable(file=open("crash_dump.txt", "w"))

log = open("diagnose_output.txt", "w", buffering=1, encoding="utf-8")
log.write("=== Diagnose Start ===\n"); log.flush()

steps = [
    ("os/sys",      lambda: None),
    ("numpy",       lambda: __import__("numpy")),
    ("torch base",  lambda: __import__("torch")),
    ("torch cuda",  lambda: __import__("torch").cuda.is_available()),
    ("dotenv",      lambda: __import__("dotenv")),
    ("pydantic",    lambda: __import__("pydantic")),
    ("transformers",lambda: __import__("transformers")),
    ("datasets",    lambda: __import__("datasets")),
    ("evaluate",    lambda: __import__("evaluate")),
    ("accelerate",  lambda: __import__("accelerate")),
    ("src.config",  lambda: __import__("src.train.config", fromlist=["config"])),
    ("src.dataset", lambda: __import__("src.train.dataset", fromlist=["prepare_datasets"])),
    ("src.train",   lambda: __import__("src.train.train", fromlist=["train"])),
]

for name, fn in steps:
    try:
        result = fn()
        msg = f"[OK]  {name}"
        if name == "torch cuda":
            import torch
            msg += f" → CUDA={torch.cuda.is_available()}, version={torch.__version__}"
        log.write(msg + "\n"); log.flush()
        print(msg)
    except Exception as e:
        msg = f"[FAIL] {name}: {e}\n{traceback.format_exc()}"
        log.write(msg + "\n"); log.flush()
        print(msg)
        break

log.write("=== Diagnose End ===\n")
log.close()
