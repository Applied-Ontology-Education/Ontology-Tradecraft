#!/usr/bin/env python3
"""Merge cco-module.ttl + accepted_el.ttl via ROBOT, reason with ELK,
output src/module_augmented.ttl."""
import subprocess
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent
MODULE   = ROOT / "cco-module.ttl"
ACCEPTED = ROOT / "generated" / "accepted_el.ttl"
OUT      = ROOT / "module_augmented.ttl"

cmd = [
    "robot",
    "merge",
    "--input", str(MODULE),
    "--input", str(ACCEPTED),
    "reason",
    "--reasoner", "ELK",
    "--output", str(OUT),
]
result = subprocess.run(cmd, capture_output=True, text=True)
print(result.stdout)
if result.returncode != 0:
    print("ERROR:", result.stderr)
    exit(1)
print(f"Wrote {OUT}")