#!/usr/bin/env python3
"""Public entry point for validating converted mask data."""
import sys

sys.path[:0] = ["/root/nano-world-model/src/mask_training", "/root/nano-world-model/src"]
from mask_training.scripts.validate_converted_data import main

if __name__ == "__main__":
    main()
