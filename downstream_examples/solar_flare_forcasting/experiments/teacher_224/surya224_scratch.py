"""H2 check: Surya at 224 from random weights, every weight trained.

The teacher (teacher224_lora.py) starts from the 4096 flare model (assets/solar_flare_weights.pth) and trains only a
new LoRA and the patch embedding. This run builds the same model at 224 with random weights (the model's own default
initialization), loads nothing, and trains every weight. Everything else is teacher224_lora.py's own main(): data,
labels, weighted BCE, learning-rate schedule, checks every validate_every steps, best.pth on validation CSS.
Only the model is swapped; teacher224_lora.py itself is not changed.

Question: does the 4096 start give the teacher an advantage at 224? Compare the best validation CSS with the
teacher's 0.597 (1114-224416); gaps under about 0.05 are within validation noise.

Run from downstream_examples/solar_flare_forcasting:
CUDA_VISIBLE_DEVICES=0 /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/teacher_224/surya224_scratch.py \
    --run_name surya_scratch --sweep --group surya_scratch --learning_rate 3e-5 --epochs 20
Results: experiments/results_224/surya_scratch/warmup_cosine_lr3.0e-05_wd1.1e-04_pwhalf_<start time>/
--resume <that folder> continues a stopped run, as in teacher224_lora.py.
"""

import teacher224_lora as teacher


def build_scratch_224(cfg):
    """The teacher's architecture at 224, built with the same arguments as load_teacher_224, random weights."""
    m = cfg["model"]
    model = teacher.HelioSpectformer1D(
        img_size=m["img_size"], patch_size=m["patch_size"], in_chans=m["in_channels"],
        embed_dim=m["embed_dim"], time_embedding=m["time_embedding"], depth=m["depth"],
        n_spectral_blocks=m["spectral_blocks"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
        drop_rate=m["drop_rate"], window_size=m["window_size"], dp_rank=m["dp_rank"],
        nglo=m["nglo"], dropout=m["dropout"], finetune=True, dtype=teacher.torch.float32,
        num_outputs=1, num_penultimate_transformer_layers=0, num_penultimate_heads=0, config=cfg,
    )
    print(f"From scratch: random weights, all {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M trainable")
    return model


# teacher.main() builds its model with add_lora(load_teacher_224(cfg), cfg): swap both
teacher.load_teacher_224 = build_scratch_224   # random weights in place of the 4096 flare model
teacher.add_lora = lambda model, cfg: model    # no LoRA, nothing frozen: every weight is trained

if __name__ == "__main__":
    teacher.main()
