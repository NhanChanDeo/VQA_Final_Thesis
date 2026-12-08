"""
Track A prompt & image preprocessing with strict parity to TRAIN/src/collator.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union
from PIL import Image, ImageOps

from .settings import ensure_safe_hf_env

ensure_safe_hf_env()


def prepare_image(image: Union[Image.Image, str, Path]) -> Image.Image:
    """Loads an image path or PIL Image, applies EXIF transpose, and converts to RGB."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            transposed = ImageOps.exif_transpose(opened)
            return transposed.convert("RGB")
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image).__name__}")


def build_prompt(question: str, image_token: str = "<image>") -> str:
    """Matches CrossVQADataCollator Track A format: '<image>\\nQuestion: {q}\\nAnswer:'."""
    q_clean = str(question or "").strip()
    if not q_clean:
        raise ValueError("Question cannot be empty.")
    return f"{image_token}\nQuestion: {q_clean}\nAnswer:"


def prepare_model_inputs(
    processor: Any,
    image: Union[Image.Image, str, Path],
    question: str,
) -> Tuple[Dict[str, Any], Tuple[int, int]]:
    """Formats a single image + question identically to CrossVQADataCollator eval mode."""
    rgb_img = prepare_image(image)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.padding_side = "left"
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

    image_token = getattr(processor, "image_token", None) or "<image>"
    prompt = build_prompt(question, image_token=image_token)
    inputs = processor(
        text=[prompt],
        images=[[rgb_img]],
        padding=True,
        return_tensors="pt",
    )
    return dict(inputs), rgb_img.size
