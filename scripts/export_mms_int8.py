"""Export MMS with its Amharic adapter as quantized weights, without fp32 weights.

Example:
    uv run --extra mms python scripts/export_mms_int8.py --output models/mms-1b-all-int8
"""

from __future__ import annotations

import argparse
from pathlib import Path


def export(model_id: str, output: Path, lang: str = "amh") -> None:
    import torch
    from torch.ao.quantization import quantize_dynamic
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(model_id, target_lang=lang)
    model = Wav2Vec2ForCTC.from_pretrained(
        model_id,
        target_lang=lang,
        ignore_mismatched_sizes=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)

    # Save config and processor metadata separately; the weight bundle has no fp32
    # checkpoint, making worker startup faster and the final image smaller.
    model.config.save_pretrained(output)
    processor.save_pretrained(output)
    torch.save(model.state_dict(), output / "int8_state.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="facebook/mms-1b-all")
    parser.add_argument("--lang", default="amh")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.model_id, args.output, args.lang)


if __name__ == "__main__":
    main()
