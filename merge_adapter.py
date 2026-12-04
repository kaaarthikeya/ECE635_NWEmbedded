"""
Merge a saved LoRA adapter into the bf16 OpenVLA base model and save the result.

finetune_bottle.py runs this automatically in a separate process after training.
Merging inside the training process crashed on Windows (access violation in
torch_cpu.dll), so it must run on its own.

Run manually:
    python merge_adapter.py <adapter_dir> <run_dir>
"""

import argparse
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor


def merge(adapter_dir, out_dir, vla_path="openvla/openvla-7b"):
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    print(f"[merge] loading bf16 base model {vla_path} on CPU ...", flush=True)
    base = AutoModelForVision2Seq.from_pretrained(
        vla_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    print(f"[merge] applying adapter from {adapter_dir} ...", flush=True)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    print(f"[merge] saving merged checkpoint to {out_dir} ...", flush=True)
    merged.save_pretrained(out_dir)
    print("[merge] done.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--vla_path", default="openvla/openvla-7b")
    args = ap.parse_args()
    merge(args.adapter_dir, args.out_dir, args.vla_path)
