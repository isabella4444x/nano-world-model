cd /root/nano-world-model

/root/miniconda3/envs/mu0/bin/python src/trace_training/extract_mu0_layout.py \
  --input-root /root/nano-world-model/data/dino_wm_data/pusht_noise \
  --output-root /root/nano-world-model/data/converted_data/pusht_noise/mu0_trace_data \
  --split val \
  --max-episodes 20 \
  --history-len 8 \
  --future-len 32 \
  --image-size 512 \
  --select-mode manual \
  --manual-density dense \
  --dense-agent-points 3 \
  --dense-block-points 6 \
  --save-visualization \
  --no-save-video \
  --overwrite