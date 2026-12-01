#!/usr/bin/env python
"""Run the repro pipeline with the MATH SDPA attention kernel forced on.

RIPPLe's RIPPLESTrainer does a double backward (create_graph=True) to compute the
restricted-inner-product / gradient-alignment penalty. The efficient & flash SDPA
attention kernels have no second derivative
(`aten::_scaled_dot_product_efficient_attention_backward is not implemented`), so we
disable them and fall back to the math implementation, which supports double-backward.

Usage: python scripts/repro_eager.py repro --config <cfg> --run-id <id>
"""
import sys, os
import torch

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
try:
    torch.backends.cuda.enable_math_sdp(True)
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run
run.main(sys.argv[1:])
