#!/usr/bin/env python3
"""Public entry point for converting a batch of PushT episodes."""
import sys

sys.path[:0] = ["/root/nano-world-model/src/mask_training", "/root/nano-world-model/src"]
from mask_training.scripts.batch_convert_pusht import main

if __name__ == "__main__":
    main()
