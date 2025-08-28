#!/bin/bash
# This script sets up the environment and runs the Python application.

export CUDA_VISIBLE_DEVICES=1
source ./.env

uv run python app.py
