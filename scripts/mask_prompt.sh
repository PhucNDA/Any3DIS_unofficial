#!/bin/bash

dataset_cfg=${1:-'configs/prompting/scannetpp.yaml'}
export PYTHONWARNINGS="ignore"
PYTHONPATH=./segmenter2d/segment-anything-2:$PYTHONPATH
export PYTHONPATH

CUDA_VISIBLE_DEVICES=4 python3 tools/mask_prompt.py --config $dataset_cfg