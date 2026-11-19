#!/bin/bash

project_name=${1}
gpu_id=${2}

export CUDA_VISIBLE_DEVICES=${gpu_id}
python ./utils/augment.py $project_name