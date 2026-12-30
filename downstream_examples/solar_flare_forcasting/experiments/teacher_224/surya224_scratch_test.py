"""Test-set predictions of the from-scratch Surya at 224 (surya224_scratch.py), scored exactly like the teacher.

This is teacher224_lora_test_all.py with the scratch model: importing surya224_scratch first swaps
teacher224_lora's model builders, so the test script builds the scratch model and loads each run's best.pth.
Neither teacher script is changed.

Run from downstream_examples/solar_flare_forcasting, after surya224_scratch.py:
CUDA_VISIBLE_DEVICES=0 /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/teacher_224/surya224_scratch_test.py \
    --sweep surya_scratch
Tests every run in experiments/results_224/surya_scratch/ that has best.pth, at its validation cut-off (0.5),
and writes test_results.json and test_predictions.csv into each run folder.
"""

import surya224_scratch  # noqa: F401  must come first: swaps the model builders in teacher224_lora
import teacher224_lora_test_all  # its "from teacher224_lora import ..." now gets the scratch builders

if __name__ == "__main__":
    teacher224_lora_test_all.main()
