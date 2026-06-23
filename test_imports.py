import sys
import faulthandler
from typing import TYPE_CHECKING

# Enable fault handler to catch segmentation faults / DLL load crashes
faulthandler.enable()

print("STEP: start", flush=True)

try:
    print("STEP: importing datasets", flush=True)
    # Some linters/IDEs may report "Import could not be resolved" for optional
    # environment packages. Use TYPE_CHECKING to make type-checkers aware of the
    # symbol while still performing the runtime import to surface real errors.
    if TYPE_CHECKING:
        from datasets import load_dataset  # pyright: ignore[reportMissingImports] # pragma: no cover
    from datasets import load_dataset  # type: ignore
    print("STEP: datasets imported successfully", flush=True)

    print("STEP: importing evaluate", flush=True)
    if TYPE_CHECKING:
        import evaluate  # pyright: ignore[reportMissingImports] # pragma: no cover
    try:
        import evaluate  # type: ignore
    except ImportError as ie:
        raise ImportError(
            "Missing required package `evaluate`. Install it with `pip install evaluate`."
        ) from ie
    print("STEP: evaluate imported successfully", flush=True)

    print("STEP: importing torch", flush=True)
    import torch
    print("STEP: torch imported successfully", flush=True)

    print("STEP: importing transformers", flush=True)
    import transformers
    print("STEP: transformers imported successfully", flush=True)

    print("STEP: importing AutoModelForSequenceClassification", flush=True)
    from transformers import AutoModelForSequenceClassification
    print("STEP: AutoModelForSequenceClassification imported successfully", flush=True)

    print("STEP: importing TrainingArguments", flush=True)
    from transformers import TrainingArguments
    print("STEP: TrainingArguments imported successfully", flush=True)

    print("STEP: importing Trainer", flush=True)
    from transformers import Trainer
    print("STEP: Trainer imported successfully", flush=True)

    print("ALL IMPORTS OK", flush=True)
except Exception as e:
    import traceback
    print("FAILED with exception:", flush=True)
    traceback.print_exc()
