"""
quant_cobra.py — Quantized Cobra Adapter (Stage-1 Only: Weight-Only Fake-Quant)

This adapter wires vlm-evaluation to cobra_1115's Stage-1 PTQ baseline:

Stage 1 guarantees:
  - weights are fake-quantized (W8/W4/W2)
  - activations remain float (no pct_hi_lo, no activation calibration)
  - no rotation / no fusion side-effects

Supported quant model_id forms:
  - cobra+3b-ptq-w8-fake
  - cobra+3b-ptq-w4-fake
  - cobra+3b-ptq-w2-fake

Legacy compatibility (accepted but treated as Stage 1 weight-only):
  - cobra+3b-ptq-w8a8-fake
  - cobra+3b-ptq-w4a4-fake
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple
import os
import re

import torch
import torch.nn as nn
from PIL.Image import Image  # noqa: F401 (kept for interface parity)

from vlm_eval.overwatch import initialize_overwatch
from vlm_eval.util.interfaces import ImageProcessor, Tokenizer

from .cobra import CobraVLM
from cobra.quantize.runtime.load_quantized_vlm import load_quantized_cobra_vlm

overwatch = initialize_overwatch(__name__)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

_BITS_RE_STAGE1 = re.compile(r"^w(?P<w>\d+)(?:a(?P<a>\d+))?$", re.IGNORECASE)


def _parse_model_id(model_id: str) -> Tuple[str, Optional[int], str]:
    """
    Returns:
      base_id:  e.g. "cobra+3b"
      w_bits:   2/4/8 or None (None => float fallback)
      backend:  "fake" | "float"

    Accepted:
      cobra+3b
      cobra+3b-ptq-w8-fake
      cobra+3b-ptq-w8a8-fake  (legacy; A ignored)
    """
    lower = model_id.lower()

    backend = "float"
    base_for_bits = model_id

    if lower.endswith("-fake"):
        backend = "fake"
        base_for_bits = model_id[:-5]  # remove "-fake"

    lower2 = base_for_bits.lower()
    if "-ptq-" not in lower2:
        return base_for_bits, None, "float"

    idx = lower2.index("-ptq-")
    base_id = base_for_bits[:idx]
    suffix = base_for_bits[idx + len("-ptq-") :]  # e.g. "w8" or "w8a8"

    m = _BITS_RE_STAGE1.fullmatch(suffix.strip())
    if not m:
        raise ValueError(
            f"Invalid PTQ bits in model_id={model_id!r}; expected -ptq-w8(-fake) etc."
        )

    w_bits = int(m.group("w"))
    if w_bits not in (2, 4, 8):
        raise ValueError(f"Unsupported weight bits W{w_bits}; Stage 1 supports W8/W4/W2.")

    return base_id, w_bits, backend


# -----------------------------------------------------------------------------
# QuantizedCobraVLM
# -----------------------------------------------------------------------------

class QuantizedCobraVLM(CobraVLM):
    """Quantized Cobra VLM adapter (Stage-1 only)."""

    def __init__(
        self,
        model_family: str,
        model_id: str,
        run_dir: Optional[Path],
        hf_token: str,
        *,
        load_precision: str = "bf16",
        ocr: bool = False,
        max_length: int = 128,
        temperature: float = 1.0,
        quant_mode: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.raw_model_id = model_id

        base_id, w_bits, backend = _parse_model_id(model_id)

        self.base_model_id = base_id
        self.w_bits = w_bits
        self.quant_backend = backend

        if w_bits is None:
            self.quant_mode = quant_mode or "float"
        else:
            self.quant_mode = f"W{w_bits}"  # Stage 1: weight-only

        overwatch.info(
            "QuantizedCobraVLM(Stage1) | raw_id=%s | base_id=%s | w_bits=%s | backend=%s | run_dir=%s",
            model_id,
            self.base_model_id,
            str(self.w_bits) if self.w_bits is not None else "<none>",
            self.quant_backend,
            str(run_dir) if run_dir else "<none>",
        )

        super().__init__(
            model_family=model_family,
            model_id=self.base_model_id,
            run_dir=run_dir,
            hf_token=hf_token,
            load_precision=load_precision,
            ocr=ocr,
            max_length=max_length,
            temperature=temperature,
            **kwargs,
        )

        self._post_load_quant_sanity_check()

    # -------------------------------------------------------------------------
    # Load (override parent)
    # -------------------------------------------------------------------------

    def load(self) -> Tuple[nn.Module, Tokenizer, ImageProcessor]:
        """
        Stage 1 behavior:
          - float fallback if no PTQ bits or backend=float
          - fake-quant weight-only if backend=fake and w_bits in {2,4,8}
        """
        if self.w_bits is None or self.quant_backend == "float":
            overwatch.info("[QuantizedCobraVLM] float path")
            return super().load()

        if self.quant_backend != "fake":
            raise ValueError(f"[QuantizedCobraVLM] Unsupported backend: {self.quant_backend}")

        # Ensure runtime loader is not affected by stale external env.
        os.environ["BACKEND"] = "fake"

        if self.run_dir is None:
            default_dir = Path("/work/asdf1234/cobra_1115")
            overwatch.warning("QuantizedCobraVLM: run_dir=None; using default=%s", str(default_dir))
            self.run_dir = default_dir

        run_dir = Path(self.run_dir)

        # Ensure cobra.load uses the base float id
        os.environ.setdefault("COBRA_MODEL_ID_OR_PATH", self.base_model_id)

        bits = f"W{self.w_bits}"

        overwatch.info(
            "[QuantizedCobraVLM] Stage-1 fake-quant: base_id=%s, bits=%s",
            self.base_model_id,
            bits,
        )

        vlm = load_quantized_cobra_vlm(
            bits=bits,
            pct_hi_lo_path=None,  # Stage 1: always None
            hf_token=self.hf_token,
            base_dtype=self.dtype,
            device=self.distributed_state.device,
            run_dir=run_dir,
            output_dir=(run_dir / "outputs" / "quantize"),
        )

        tokenizer = vlm.llm_backbone.tokenizer
        img_proc = vlm.vision_backbone.image_transform
        return vlm, tokenizer, img_proc

    # -------------------------------------------------------------------------
    # Sanity
    # -------------------------------------------------------------------------

    def _post_load_quant_sanity_check(self) -> None:
        overwatch.debug(
            "[post_load] raw_id=%s | base_id=%s | w_bits=%s | backend=%s | quant_mode=%s",
            self.raw_model_id,
            self.base_model_id,
            str(self.w_bits) if self.w_bits is not None else "<none>",
            self.quant_backend,
            self.quant_mode,
        )

