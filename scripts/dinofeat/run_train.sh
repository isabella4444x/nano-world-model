cd /root/nano-world-model
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/dino_wm/bin/python src/dinofeat_training/train.py \
  --config-name train.yaml env=pusht frameskip=5 num_hist=3