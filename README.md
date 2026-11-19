# MorphGen

MorphGen generates URDFs for random serial robot arms with an ALOHA gripper. You can generate the arm description and its RoboTwin and cuRobo configuration files on a CPU. An optional GPU step uses inverse kinematics to choose a home configuration.

## Installation

From the repository root, install the CPU dependencies in a Python 3.10 environment. These versions match RoboMorpher’s tokenizer data generator. [Pinned dependencies](requirements.txt)

```bash
python -m pip install -r requirements.txt
```

## Generate an arm on a CPU

Run this command from the repository root to generate one six-joint arm using one worker.

```bash
python utils/generate_random_urdfs.py \
  --data_num 1 --min_joints 6 --max_joints 6 \
  --processes 1 --project_name demo
```

Open `embodiments/demo/robo0/single_arm_raw.urdf` in a URDF viewer. The model uses relative mesh paths, so keep the robot directory and `embodiments/templates/` in their original layout.

The Bash wrapper takes the robot count, minimum and maximum arm joint counts, worker count, and project name in that order. View its options with `bash scripts/generate.sh --help`. This example generates ten arms with six or seven joints using two workers.

```bash
bash scripts/generate.sh 10 6 7 2 demo_batch
```

The bundled RoboTwin templates support **2–8 arm joints**, excluding the gripper joints. Use a new project name for each batch. Reusing a name overwrites files for matching robot indices and can leave files from the previous run.

## Generated files

Each project has a `random_urdf_config.json` index listing the arm joint names, joint count, and intended augmented URDF path. Each `roboN/` directory contains the following files after CPU generation.

- `single_arm_raw.urdf` contains the generated arm and gripper. Use this file immediately after generation.
- `config.yml` contains the RoboTwin configuration and references `single_arm.urdf`.
- `curobo_raw.yml` configures cuRobo for the raw model. `curobo.yml` configures it for the augmented model. Both use the collision spheres in `collision_random.yml`.

Pass `--only_urdf` to either generation command to skip the cuRobo YAML files, including the collision spheres. The raw URDF, RoboTwin configuration, and project index are still written. The index and cuRobo YAMLs store absolute paths from generation time. If you move the project, update those paths before use.

## Choose a home configuration on a GPU

Generate the project with its cuRobo files, as in the first example. This step also requires CUDA-enabled PyTorch and NVIDIA cuRobo. The tested versions are PyTorch `2.8.0+cu128` and NVIDIA cuRobo `0.7.8`. Install cuRobo for your PyTorch and CUDA build. Run the following command for project `demo` on GPU 0.

```bash
bash scripts/run_augment.sh demo 0
```

For each arm, the augmenter tests sampled end-effector poses with self-collision checking. When it finds a valid solution, it writes `single_arm.urdf` alongside the raw URDF. Check the per-robot result before using the augmented path in the project index or a downstream configuration.

## How arms are sampled

MorphGen samples the arm joint count uniformly between the requested bounds, then samples link lengths and rescales them to a sampled total length. The first link offset points along world +Z. For subsequent offsets, the generator selects one coordinate axis 60% of the time, two axes 39%, and all three axes 1%. Single-axis offsets use X, Y, and Z with probabilities of 15%, 15%, and 70%. Two-axis offsets use XZ, YZ, and XY with probabilities of 45%, 45%, and 10%. The generator rejects directions close to the reverse of the previous offset.

The revolute arm joints rotate about their local Z axes. Sampled joint-frame orientations determine how those axes appear in world coordinates. Gripper geometry and robot configuration templates live under `embodiments/templates/`.

## Normalize joint axes

For a serial-chain URDF with movable joints and no fixed attachments, the normalization utility re-expresses movable joint axes along local +Z by adjusting joint and link frames. For an input file named `serial_arm.urdf`, write the result alongside it to preserve relative mesh paths.

```bash
bash scripts/urdf_normalized.sh serial_arm.urdf serial_arm_normalized.urdf
```

The utility merges fixed joints and can disconnect branches. Use the original URDF for the bundled ALOHA gripper and camera, which have a branched link tree.
