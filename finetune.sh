#!/bin/bash
# Set the dataset directory explicitly

torchrun \
   --rdzv-backend=c10d \
   --rdzv-endpoint=localhost:0 \
   --nnodes=1 \
   --nproc-per-node=1 \
   --no-python \
  m4t_finetune \
   --mode SPEECH_TO_SPEECH \
   --train_dataset /home/omar/seamless_communication/m4t_dataset/train_manifest.json \
   --eval_dataset /home/omar/seamless_communication/m4t_dataset/validation_manifest.json \
   --learning_rate 5e-6 \
   --warmup_steps 2000 \
   --max_epochs 15 \
   --patience 8 \
   --model_name seamlessM4T_v2_large \
   --save_model_to /home/omar/seamless_communication/m4t_dataset/checkpoint-en-to-ar-v2.pt \
   --batch_size 16 \
   --log_steps 100 \
   --eval_steps 100