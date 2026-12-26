#!/usr/bin/env bash

python -m torch.distributed.run --standalone --nproc_per_node=2 -m training.main \
  --train-data "../../datasets/priors_train.csv" \
  --val-data "../../datasets/priors_val.csv" \
  --model ViT-B-32 \
  --pretrained laion2b_s34b_b79k \
  --name priors_B32_5k \
  --niter 5000 \
  --batch-size 32 \
  --lr 2e-5 \
  --semantic-lr 2e-6 \
  --wd 0.05 \
  --warmup-iter 200 \
  --val-freq 1000 \
  --save-checkpoint-freq 1000 \
  --precision fp32 \
  --grad-checkpointing
