import os
import time
import numpy as np
from pathlib import Path
from urdf_augment_utils import URDF_Augmenter


def quaternion_multiply(q1, q2):
    """Hamilton product for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])

def get_robot_names(robot_dir):
    """Get all robot folder names in the given directory.
    
    Args:
        robot_dir (str): Path to the directory containing robot folders
        
    Returns:
        list: List of robot folder names
    """
    path = Path(robot_dir)
    robot_names = [p.name for p in path.iterdir() if p.is_dir()]
    return sorted(robot_names, key=lambda x: int(x.replace("robo", "")))


def generate_test_configs(choose_num=5096):
    """Generate test configurations for IK solving.
    
    Args:
        choose_num (int): Number of configurations to generate
        
    Returns:
        numpy.ndarray: Array of shape (choose_num, 7) with [x,y,z,qw,qx,qy,qz]
    """
    x_range = np.arange(0.2, 0.4 + 1e-3, 0.03)
    y_range = np.arange(-0.25, 0.25 + 1e-3, 0.05)
    z_range = np.arange(0.18, 0.51 + 1e-3, 0.03)
    
    X, Y, Z = np.meshgrid(x_range, y_range, z_range)
    
    x_coords = X.flatten() + np.random.normal(0, 0.01, X.size)
    y_coords = Y.flatten() + np.random.normal(0, 0.01, Y.size)
    z_coords = Z.flatten() + np.random.normal(0, 0.01, Z.size)
    
    y_rotations = np.linspace(0, np.pi/2, 5)
    base_quat = np.array([0.707, 0.0, -0.707, 0.0])
    
    config = []
    for i in range(min(len(x_coords), choose_num)):
        rot_angle = np.random.choice(y_rotations) + np.random.normal(0, 0.05)
        
        cos_half = np.cos(rot_angle / 2)
        sin_half = np.sin(rot_angle / 2)
        rot_quat = np.array([cos_half, 0, sin_half, 0])
        
        # Compose rotations.  Element-wise multiplication is not quaternion
        # composition and can generate a different/degenerate orientation.
        final_quat = quaternion_multiply(base_quat, rot_quat)
        final_quat = final_quat / np.linalg.norm(final_quat)
        
        config.append([x_coords[i], y_coords[i], z_coords[i],
                      final_quat[0], final_quat[1], final_quat[2], final_quat[3]])
    
    return np.array(config)


def main():
    """Main entry for batch URDF augmentation."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('project_name', type=str, default=None)
    
    project_name = parser.parse_args().project_name

    # Configuration
    batch_num = 50
    max_cache_len = 20
    timeout = 15
    
    # Setup paths
    current_file_path = os.path.abspath(__file__)
    parent_directory = os.path.dirname(current_file_path)
    robot_dir = os.path.join(parent_directory, f'../embodiments/{project_name}')
    
    # Get all robot names
    robot_names = get_robot_names(robot_dir)
    total_robots = len(robot_names)
    print(f"[INFO] Found {total_robots} robots to process")
    
    # Initialize augmenter
    augmenter = URDF_Augmenter(
        batch_num=batch_num,
        queue_len=max_cache_len,
        robot_path=robot_dir,
        timeout=timeout
    )
    print(f"[INFO] URDF_Augmenter initialized with queue_len={max_cache_len}")
    test_configs = generate_test_configs()
    
    # Initialize results tracking
    results = []
    start_time = time.time()
    
    # Fill the queue initially
    robot_idx = 0
    initial_fill = min(max_cache_len, total_robots)
    for i in range(initial_fill):
        if augmenter.push(robot_names[robot_idx]):
            print(f"[INFO] Added {robot_names[robot_idx]} to queue")
            robot_idx += 1
    
    # Main processing loop
    processed_count = 0
    
    while len(augmenter.solver_queue) > 0:
        # Check if the first solver is ready
        success, solver_proc = augmenter.pop()
        
        if not success:
            # No ready solver, wait a bit
            time.sleep(2)
            ready_count = augmenter.check_ready_solvers()
            queue_size = augmenter.get_queue_size()
            print(f"[INFO] Waiting for solvers... (ready: {ready_count}/{queue_size})")
            continue
        
        # Process the robot
        robot_name = solver_proc.robot_name
        print(f"\n[INFO] Processing {robot_name} ({processed_count + 1}/{total_robots})...")
        
        # Perform augmentation
        augment_start = time.time()
        augment_success = augmenter.augment_robot(solver_proc, test_configs)
        augment_time = time.time() - augment_start
        
        if augment_success:
            print(f"\033[92m[SUCCESS] {robot_name} augmented in {augment_time:.2f}s\033[0m")
            output_path = os.path.join(robot_dir, robot_name, "single_arm.urdf")
            print(f"[INFO] Saved to: {output_path}")
        else:
            print(f"\033[31m[FAILED] {robot_name} - no valid IK solution found\033[0m")
        
        results.append({
            'robot': robot_name,
            'success': augment_success,
            'time': augment_time
        })
        processed_count += 1
        
        # Terminate the used solver
        solver_proc.terminate()
        
        # Add more robots to queue if available
        while robot_idx < total_robots and augmenter.get_queue_size() < max_cache_len:
            if augmenter.push(robot_names[robot_idx]):
                print(f"[INFO] Added {robot_names[robot_idx]} to queue")
                robot_idx += 1
            else:
                break
    
    # Process completion
    total_time = time.time() - start_time
    print(f"Total robots processed: {len(results)}/{total_robots}")
    print(f"Total time: {total_time:.2f}s")
    
if __name__ == "__main__":
    main()
