"""
quant_cobra.py — Quantized Cobra Adapter (BITS-driven PTQ entry)

This adapter wires vlm-evaluation to cobra_1115's PTQ runtime.

Key behavior:
  - The quant "BITS" spec is treated as a single source of truth:
      * Prefer env var BITS (passed through as-is; e.g., W4, W4A8, A8)
      * Fallback to parsing model_id "-ptq-<bits>-" suffix for backward compatibility
  - Backend routing:
      * model_id ending with "-fake" => backend="fake"
      * otherwise => backend="float" (falls back to CobraVLM.load)

Notes:
  - This file does NOT implement activation quant; it only forwards BITS.
  - No fail-fast or warning for unimplemented A-quant spec (per user request).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple
import os

import torch  # noqa: F401 (kept for parity; some repos expect torch import here)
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

def _parse_model_id_base_and_backend(model_id: str) -> Tuple[str, str, Optional[str]]:
    """
    Returns:
      base_id:     e.g. "cobra+3b"
      backend:     "fake" | "float"
      bits_hint:   optional bits string extracted from model_id suffix after "-ptq-"
                  (e.g., "w8", "w4a8", "a8"), WITHOUT validation.
                  Only used as fallback when env BITS is unset.

    Accepted examples:
      cobra+3b
      cobra+3b-ptq-w8-fake
      cobra+3b-ptq-w8a8-fake
      cobra+3b-ptq-a8-fake
    """
    lower = model_id.lower()

    backend = "float"
    base_for_bits = model_id

    if lower.endswith("-fake"):
        backend = "fake"
        base_for_bits = model_id[:-5]  # remove "-fake"

    lower2 = base_for_bits.lower()
    if "-ptq-" not in lower2:
        # No PTQ suffix; treat as float-ish base id.
        return base_for_bits, backend, None

    idx = lower2.index("-ptq-")
    base_id = base_for_bits[:idx]
    bits_hint = base_for_bits[idx + len("-ptq-") :].strip()  # e.g. "w8" or "w4a8" or "a8"
    return base_id, backend, bits_hint or None


def _resolve_bits_spec(model_id: str) -> Optional[str]:
    """
    Resolve BITS spec with precedence:
      1) env var BITS (passed through as-is)
      2) model_id "-ptq-<bits>-" suffix (lower/upper preserved? we normalize to upper)
      3) None (no bits specified)

    IMPORTANT:
      - No validation, no warning, no fail-fast.
      - Returns string like "W8", "W4A8", "A8" when possible.
    """
    env_bits = os.environ.get("BITS", "").strip()
    if env_bits:
        return env_bits

    base_id, backend, bits_hint = _parse_model_id_base_and_backend(model_id)
    if not bits_hint:
        return None

    # Normalize model_id hint to a canonical-looking form:
    #  - allow "w4a8" -> "W4A8"
    #  - allow "a8"   -> "A8"
    return bits_hint.upper()


# -----------------------------------------------------------------------------
# QuantizedCobraVLM
# -----------------------------------------------------------------------------

class QuantizedCobraVLM(CobraVLM):
    """Quantized Cobra VLM adapter."""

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

        base_id, backend, _bits_hint = _parse_model_id_base_and_backend(model_id)

        self.base_model_id = base_id
        self.quant_backend = backend

        bits_spec = _resolve_bits_spec(model_id)
        self.bits_spec = bits_spec  # may be None
        self.quant_mode = quant_mode or (bits_spec if bits_spec is not None else "float")

        overwatch.info(
            "QuantizedCobraVLM| raw_id=%s | base_id=%s | backend=%s | bits=%s | run_dir=%s",
            model_id,
            self.base_model_id,
            self.quant_backend,
            self.bits_spec if self.bits_spec is not None else "<none>",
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
        Behavior:
          - float path if backend=float
          - fake path if backend=fake (forwards BITS spec as-is to cobra runtime)

        Notes:
          - This adapter does NOT enforce W-only. A bits may be present and are forwarded.
          - No fail-fast/warning if A-quant isn't implemented yet (per user request).
        """
        if self.quant_backend == "float":
            overwatch.info("[QuantizedCobraVLM] float path")
            return super().load()

        if self.quant_backend != "fake":
            raise ValueError(f"[QuantizedCobraVLM] Unsupported backend: {self.quant_backend}")

        # Ensure runtime loader is not affected by stale external env.
        os.environ["BACKEND"] = "fake"

        if self.run_dir is None:
            default_dir = Path("/work/asdf1234/cobra_1115")
            # Keep existing behavior: pick a default without failing.
            # (User requested no warning for bits; run_dir warning is acceptable but keep it anyway.)
            overwatch.warning("QuantizedCobraVLM: run_dir=None; using default=%s", str(default_dir))
            self.run_dir = default_dir

        run_dir = Path(self.run_dir)

        # Ensure cobra.load uses the base float id
        os.environ.setdefault("COBRA_MODEL_ID_OR_PATH", self.base_model_id)

        # Prefer resolved bits; if None, fall back to float path (no bits specified).
        if not self.bits_spec:
            overwatch.info("[QuantizedCobraVLM] fake backend but bits unspecified; falling back to float path")
            return super().load()

        bits = self.bits_spec

        overwatch.info(
            "[QuantizedCobraVLM] PTQ load: base_id=%s, bits=%s, backend=fake",
            self.base_model_id,
            bits,
        )

        vlm = load_quantized_cobra_vlm(
            bits=bits,               # pass-through (e.g., W4, W4A8, A8)
            pct_hi_lo_path=None,     # Always None from vlm-evaluation side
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
            "[post_load] raw_id=%s | base_id=%s | backend=%s | bits=%s | quant_mode=%s",
            self.raw_model_id,
            self.base_model_id,
            self.quant_backend,
            self.bits_spec if self.bits_spec is not None else "<none>",
            self.quant_mode,
        )

