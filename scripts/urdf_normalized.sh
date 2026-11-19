#!/bin/sh

# For example:
# bash scripts/urdf_normalized.sh robot.urdf robot_normalized.urdf

input_urdf=${1}
output_urdf=${2}

if [ $# -ne 2 ]; then
    echo Usage: bash scripts/urdf_normalized.sh input.urdf output.urdf
    exit 1
fi

python3 utils/urdf_normalized.py ${input_urdf} ${output_urdf}