import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load(model_id: str, precision: str):
    """Load a model at fp16, int8 (LLM.int8) or int4 (NF4 + double quant)."""
    if not torch.cuda.is_available():
        raise RuntimeError("Syntony requires a CUDA GPU.")
    tok = AutoTokenizer.from_pretrained(model_id)
    kwargs = dict(device_map={"": 0})
    if precision == "fp16":
        kwargs["dtype"] = torch.float16
    elif precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["dtype"] = torch.float16
    elif precision == "int4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["dtype"] = torch.float16
    else:
        raise ValueError(f"Unknown precision: {precision}")
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    return model, tok


def unload(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
