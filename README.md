# Solar flare forecasting: distilling Surya into small models

This project forecasts whether an M1.0 or stronger flare will occur in the next 24 hours. The input is two SDO images taken one hour apart, each with 13 channels at 224 × 224 pixels.

1. **Teacher:** the released Surya flare model, trained at 4096 × 4096, is fine-tuned at 224 × 224 with LoRA.
2. **Teacher selection:** a 20-trial sweep is run, and the most stable trial is picked by a rank sum over its validation curve.
3. **Students:** a CNN (7.3M weights) and a TinyViT-5M (5.1M weights) are trained from scratch with logit and feature distillation from the teacher.

The code is in `downstream_examples/solar_flare_forcasting/`, with settings in `config_224.yaml`. `surya/` holds the Surya model code that the teacher is built from.

## Setup

```bash
uv sync && source .venv/bin/activate
uv pip install zarr
wandb login
```

## Run

Run these from `downstream_examples/solar_flare_forcasting`.

The flare labels of the original 4096 × 4096 benchmark are on Hugging Face at [nasa-ibm-ai4science/surya-bench-flare-forecasting](https://huggingface.co/datasets/nasa-ibm-ai4science/surya-bench-flare-forecasting), and `download_data.sh` downloads them. The 224 × 224 images are available from the author on request. Put them at the repository root as `surya-bench-224-interarea.zarr`.

```bash
# Data:
bash download_data.sh
python experiments/build_assets_224.py

# Teacher
wandb sweep experiments/teacher_224/sweep_css.yaml
wandb agent --count 20 <sweep id>
python experiments/teacher_224/rank_trials.py
python experiments/teacher_224/teacher224_lora_test.py --run_name sweep_correct_css/<trial>
python experiments/teacher_224/teacher224_lora_cache.py

# Students: --model cnn or tinyvit, --kd logit_feature
python experiments/student/sweep_student224.py --model cnn --kd logit_feature
wandb agent --count 20 <sweep id>
python experiments/teacher_224/rank_trials.py --sweep_dir experiments/results_224/students/cnn_logit_feature \
    --out experiments/results_224/students/cnn_logit_feature_selection.csv
python experiments/student/test_student224.py experiments/results_224/students/cnn_logit_feature/<run>
```


## Credits

The 4096 × 4096 Surya solar flare model, which the teacher starts from, and the model architecture (`surya/`) are taken from [NASA-IMPACT/Surya](https://github.com/NASA-IMPACT/Surya):

```bibtex
@article{roy2025surya,
  title={Surya: Foundation Model for Heliophysics},
  author={Roy, Sujit and Schmude, Johannes and Lal, Rohit and Gaur, Vishal and Freitag, Marcus and Kuehnert, Julian and van Kessel, Theodore and Hegde, Dinesha V and Mu{\~n}oz-Jaramillo, Andr{\'e}s and Jakubik, Johannes and others},
  journal={arXiv preprint arXiv:2508.14112},
  year={2025}
}
```
