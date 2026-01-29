"""
Template builder for field_calibrate_batch.py

Copy this file into your PINN_beam repo (e.g., /home/oem/PINN/PINN_beam/field_model_builder.py)
and adjust build_model_from_ckpt() to match your checkpoint format + model class.

Then run:
  --builder "field_model_builder:build_model_from_ckpt"
"""

from __future__ import annotations
import torch

def build_model_from_ckpt(ckpt: dict) -> torch.nn.Module:
    """
    Must return an nn.Module with a forward() compatible with either:
      y = model(x, theta)   or   y = model(x_augmented)

    Expected shapes:
      x: [B, Cin, 256]
      theta: [B, D]  (D=4 by default)

      y: [B, Cout, 256] where Cout>=2 and channels 0/1 are wl/wr in mm
    """
    # --- EXAMPLE ONLY: replace with your real import + config ---
    # from pinn_beam.models.cno import CNO1D
    # cfg = ckpt["model_cfg"]  # or ckpt["args"], etc.
    # model = CNO1D(**cfg)

    raise NotImplementedError(
        "Edit build_model_from_ckpt() to instantiate your model class and load the state_dict."
    )
