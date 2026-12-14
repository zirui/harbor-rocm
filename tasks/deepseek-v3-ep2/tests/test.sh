#!/bin/sh
set -eu
exec torchrun --standalone --nproc-per-node=2 /tests/verify.py
