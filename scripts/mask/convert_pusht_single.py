#!/usr/bin/env python3
"""Public entry point for converting one PushT episode."""
import sys

sys.path[:0] = ["/root/nano-world-model/src/mask_training", "/root/nano-world-model/src"]
from mask_training.scripts.convert_pusht_single import main

if __name__ == "__main__":
    main()
