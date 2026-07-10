cd /root/nano-world-model

unset HF_ENDPOINT
export HF_HOME=/root/nano-world-model/data/results/hf_cache

CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/mu0/bin/python src/trace_training/train_trace_mu0.py \
  --data_root /root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data \
  --data_format mu0_layout \
  --job_name pusht_mu0_trace_100ep_3agent6block \
  --history_len 8 \
  --future_len 32 \
  --n_min 1 \
  --n_max 9 \
  --image_size 256 \
  --batch_size 2 \
  --num_workers 4 \
  --steps 50000 \
  --log_freq 50 \
  --save_freq 2000 \
  --eval_every_n_steps 2000 \
  --eval_max_batches 10 \
  --vis_num_samples 4 \
  --device cuda \
  --dtype bfloat16 \
  --gradient_checkpointing \
  --vlm_model_name /root/nano-world-model/data/results/hf_models/SmolVLM2-256M-Video-Instruct \
  --load_vlm_weights \
  --num_vlm_layers 20 \
  --num_expert_layers 20 \
  --expert_width_multiplier 0.5 \
  --freeze_vision_encoder \
  --train_expert_only \
  --lr 1e-4 \
  --no-use_dino \
  --no-trace_done_head \
  --wandb_enable \
  --wandb_mode online