import os
import time
import numpy as np
from embodiment_verifier import Embodiment_Verifier
import yaml

def get_robot_names(robot_dir):
    """Get all robot folder names in the given directory.

    Args:
        robot_dir (str): Path to the directory containing robot folders.

    Returns:
        list: List of robot folder names.
    """
    name_list = [name for name in os.listdir(robot_dir) if os.path.isdir(os.path.join(robot_dir, name))]
    return sorted(name_list, key=lambda x: int(x.replace("robo", "")))
    
# JUST FOR EXAMPLE, YOU JUST NEED TO PROVIDE NUMPY FOR VERIFICATION
def read_poses_from_yaml(yaml_path):
    """Read all episodes' target_poses from a YAML file.

    Args:
        yaml_path (str): Path to the YAML file.

    Returns:
        list: A list of shape (N, m, 7), where N is the number of episodes,
              m is the number of batches per episode, and 7 is the pose dimension.
    """
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    poses_list = []
    for episode, content in data.items():
        if "target_poses" in content:
            poses_list.append(content["target_poses"])
    return poses_list

def read_task_config(task_name):
    """Read the configuration file for a given task.

    Args:
        task_name (str): The name of the task.

    Returns:
        dict: The configuration dictionary loaded from the YAML file.
    """
    config_path = os.path.join("./embodiment_for_task", task_name, "config.yml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def main(task_name):
    """Main entry for batch embodiment verification."""
    config = read_task_config(task_name)
    print(f"[INFO] Loaded config for task '{task_name}': {config}")
    robot_dir = "./embodiments/random_urdf"
    max_cache_len = config["max_cache_len"]
    success_threshold = config["success_threshold"]
    timeout = 5  # seconds for each planner to be ready
    check_batch_size = config["check_batch_size"]
    poses_path = os.path.join("./embodiment_for_task", task_name, "check_pose.yml")

    # 1. Get all robot names
    robot_names = get_robot_names(robot_dir)
    print(f"[INFO] Found {len(robot_names)} robots: {robot_names[:5]}{'...' if len(robot_names) > 5 else ''}")

    # 2. Initialize verifier
    verifier = Embodiment_Verifier(queue_len=max_cache_len, 
                                   robot_path=robot_dir, 
                                   success_threshold=success_threshold,
                                   check_batch_size=check_batch_size,
                                   timeout=timeout)
    print(f"[INFO] Embodiment_Verifier initialized with queue_len={max_cache_len}")
    # 3. Fill the queue initially
    robot_idx = 0
    while len(verifier.planner_queue) < max_cache_len and robot_idx < len(robot_names):
        success = verifier.push(robot_names[robot_idx])
        robot_idx += 1

    # 4. Main evaluation loop
    results = []
    while len(verifier.planner_queue) > 0:

        success, planner_proc = verifier.pop()
        if not success:
            time.sleep(2)
            print(f"[INFO] No ready planner, waiting for 2 seconds")
            continue
        else:
            success_flag = False
            while robot_idx < len(robot_names) and (not success_flag):
                print(f"[INFO] Push {robot_names[robot_idx]} to queue")
                success = verifier.push(robot_names[robot_idx])
                robot_idx += 1
                if success:
                    success_flag = True

        poses_list = read_poses_from_yaml(poses_path)
        check_poses = np.array(poses_list[0])

        # evaluate
        print(f"[INFO] Verifying {planner_proc.robot_name} with {len(check_poses)} poses")
        result = verifier.verifier_robot(planner_proc, check_poses)
        if result:
            print(f"\033[92m[RESULT] {planner_proc.robot_name}: Success\033[0m")
        else:
            print(f"\033[31m[RESULT] {planner_proc.robot_name}: Fail\033[0m")
        results.append((planner_proc.robot_name, result))
        planner_proc.terminate()

    print("[INFO] All robots evaluated.")
    for name, res in results:
        print(f"{name}: {'SUCCESS' if res else 'FAIL'}")

    verifier.reset()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("task_name", type=str, help="task name, for example, adjust_bottle")
    args = parser.parse_args()
    main(args.task_name)
