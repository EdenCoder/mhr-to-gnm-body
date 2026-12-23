#!/usr/bin/env python3
"""Drop-in CLI alias for mhr_to_gnm_model.py (Separate Identity & Pose+Digit MHR -> GNM Body V4 Transfer)."""
try:
    from .mhr_to_gnm_model import main
except ImportError:
    from mhr_to_gnm_model import main

if __name__ == "__main__":
    main()
