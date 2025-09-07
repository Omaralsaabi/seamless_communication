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
   --train_dataset /mnt/adata/tarjimly/try-speech-translation-models/seamless_communication/~/m4t_arabic_dataset/train_manifest.json \
   --eval_dataset /mnt/adata/tarjimly/try-speech-translation-models/seamless_communication/~/m4t_arabic_dataset/validation_manifest.json \
   --learning_rate 1e-6 \
   --warmup_steps 100 \
   --max_epochs 10 \
   --patience 5 \
   --model_name seamlessM4T_v2_large \
   --save_model_to /mnt/adata/tarjimly/try-speech-translation-models/seamless_communication/~/m4t_arabic_dataset/checkpoint.pt \
   --batch_size 1 \
   --log_steps 100 \
   --eval_steps 100