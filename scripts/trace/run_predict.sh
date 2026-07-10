cd /root/nano-world-model
unset HF_ENDPOINT
export HF_HOME=/root/nano-world-model/data/results/hf_cache

CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/mu0/bin/python src/trace_training/predict_trace_mu0.py \
  --checkpoint /root/nano-world-model/data/results/trace_train_mu0/20260710_164013_pusht_mu0_trace_100ep_3agent6block/checkpoints/final.pt \
  --test_dirs '[/root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data/val/episode_*]' \
  --delta_stats_path /root/nano-world-model/data/results/trace_train_mu0/20260710_164013_pusht_mu0_trace_100ep_3agent6block/delta_stats.json \
  --first_frame_only true \
  --first_frame_offset '[4,8,12]' \
  --n_min 9 \
  --n_max 9 \
  --use_kp_from_dataset true \
  --use_depth_from none \
  --no_provide_history false \
  --num_samples_for_metrics 5 \
  --diagnose_alignment true \
  --output_dir /root/nano-world-model/data/results/trace_train_mu0/20260710_164013_pusht_mu0_trace_100ep_3agent6block/predict_final/val_w_history \
  --seed 0