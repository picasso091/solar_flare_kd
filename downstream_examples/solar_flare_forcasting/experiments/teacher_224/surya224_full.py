"""Surya at 224 from the 4096 flare weights, every weight trained (no LoRA).

The teacher (teacher224_lora.py) starts from the same 4096 weights but trains only a new LoRA and the patch embedding.
surya224_scratch.py trains every weight but starts from random weights. This run is the missing third arm:
    teacher vs this run: does freezing most of the model hurt?
    scratch vs this run: do the 4096 weights help at 224?
Everything else is teacher224_lora.py's own main(): data (224 images only), labels, weighted BCE, learning-rate
schedule, checks every validate_every steps, best.pth on validation CSS. teacher224_lora.py itself is not changed.

Run from downstream_examples/solar_flare_forcasting:
CUDA_VISIBLE_DEVICES=1 /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/teacher_224/surya224_full.py \
    --run_name surya_full --sweep --group surya_full --patience 20
Results: experiments/results_224/surya_full/<decay>_lr<..>_wd<..>_pw<..>_<start time>/
Test: surya224_scratch_test.py --sweep surya_full (same architecture; each run's best.pth replaces all its weights).
"""

import teacher224_lora as teacher


def train_everything(model, cfg):
    """In place of add_lora: no LoRA, every weight trainable (load_teacher_224 returns them frozen)."""
    for p in model.parameters():
        p.requires_grad = True
    print(f"From the 4096 weights: all {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M trainable")
    return model


# teacher.main() builds its model with add_lora(load_teacher_224(cfg), cfg): keep the loading, swap add_lora
teacher.add_lora = train_everything

if __name__ == "__main__":
    teacher.main()
