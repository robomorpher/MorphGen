import xml.etree.ElementTree as ET
import numpy as np
import os
import re
import transforms3d as tf3d
import torch
import random
import multiprocessing as mp
import time
from collections import deque
import yaml

# cuRobo
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass


class URDF_Augmenter:
    """URDF Augmenter class with IK solver queue management."""
    
    def __init__(self, batch_num=5096, queue_len=5, 
                 robot_path="embodiments/random_urdf",
                 timeout=10):
        """Initialize the URDF augmenter.
        
        Args:
            batch_num (int): Number of test configurations to generate
            queue_len (int): Maximum queue length for IK solvers
            robot_path (str): Root path for loading robotic arms
            timeout (int): Timeout for IK solver operations
        """
        self.batch_num = batch_num
        self.queue_len = queue_len
        self.robot_path = robot_path
        self.timeout = timeout
        self.solver_queue = deque(maxlen=queue_len)
        
    def push(self, robot_name="robo0"):
        """Asynchronously add new IK solver to queue.
        
        Args:
            robot_name (str): Robot name, corresponding to folder name under path
            
        Returns:
            bool: True if initialization started, False if queue is full or file error
        """
        # Check if queue is full
        if len(self.solver_queue) >= self.queue_len:
            print(f"[WARNING] Queue is full (max size: {self.queue_len})")
            return False
        
        # Build robot path
        robot_dir = os.path.join(self.robot_path, robot_name)
        curobo_path = os.path.abspath(os.path.join(robot_dir, "curobo_raw.yml"))
        urdf_path = os.path.abspath(os.path.join(robot_dir, "single_arm_raw.urdf"))
        
        if not os.path.exists(curobo_path):
            print(f"[ERROR] curobo_raw.yml not found at {curobo_path}")
            return False
            
        if not os.path.exists(urdf_path):
            print(f"[ERROR] single_arm_raw.urdf not found at {urdf_path}")
            return False
        
        # Create and start solver process
        solver_proc = SolverProcess(robot_name, robot_dir, curobo_path, urdf_path, self.batch_num)
        if solver_proc.start_async():
            self.solver_queue.append(solver_proc)
            print(f"[INFO] Added {robot_name} to queue. Queue size: {len(self.solver_queue)}")
            return True
        else:
            return False
    
    def pop(self):
        """Pop the first solver from queue.
        
        Returns:
            tuple: (success, result) where:
                - If success=True, result is SolverProcess object
                - If success=False, result is error message string
        """
        # Check if queue is empty
        if len(self.solver_queue) == 0:
            error_msg = "Cannot pop: Queue is empty, no solver available"
            print(f"\033[33m[WARN] {error_msg}\033[0m")
            return False, error_msg
        
        # Check if the first solver has completed initialization
        first_solver = self.solver_queue[0]
        first_solver.check_ready()
        
        if first_solver.status != "READY":
            error_msg = f"Cannot pop: First solver ({first_solver.robot_name}) is not ready yet (status: {first_solver.status})"
            print(f"\033[33m[WARN] {error_msg}\033[0m")
            return False, error_msg
        
        # First solver is ready, can pop
        solver_proc = self.solver_queue.popleft()
        print(f"[INFO] Successfully popped {solver_proc.robot_name} from queue. Remaining size: {len(self.solver_queue)}")
        return True, solver_proc
    
    def augment_robot(self, solver_proc, test_configs):
        """Augment URDF for specified robot using IK solver.
        
        Args:
            solver_proc (SolverProcess): SolverProcess object to use
            test_configs (numpy.ndarray): Target pose configurations, shape (N, 7)
                                         each row is [x,y,z,qw,qx,qy,qz]
        
        Returns:
            bool: True if augmentation successful, False otherwise
        """
        if solver_proc is None:
            print("[ERROR] solver_proc is None")
            return False
        
        # Check test_configs shape
        if len(test_configs.shape) != 2 or test_configs.shape[1] != 7:
            print(f"[ERROR] test_configs should be shape (N, 7), got {test_configs.shape}")
            return False
        
        # Wait for solver to be ready
        start_time = time.time()
        while time.time() - start_time < self.timeout:
            if solver_proc.check_ready():
                break
            time.sleep(0.5)
        else:
            print(f"[ERROR] {solver_proc.robot_name} not ready for augmentation (timeout)")
            return False
        
        try:
            # Send augment command
            cmd = {
                "cmd": "augment",
                "test_configs": test_configs
            }
            
            result = solver_proc.send_command(cmd, timeout=self.timeout)
            
            if "error" in result:
                print(f"[ERROR] Error during augmentation: {result['error']}")
                return False
            
            success = result.get('success', False)
            if success:
                print(f"\033[92m[INFO] {solver_proc.robot_name} augmentation successful\033[0m")
            else:
                print(f"\033[31m[INFO] {solver_proc.robot_name} augmentation failed - no valid IK solution found\033[0m")
            
            return success
            
        except Exception as e:
            print(f"[ERROR] Error during robot augmentation: {str(e)}")
            return False
    
    def reset(self):
        """Clear all queue and terminate processes."""
        queue_size = len(self.solver_queue)
        if queue_size == 0:
            print(f"[INFO] Queue is empty. Reset not required")
            return
            
        for solver_proc in self.solver_queue:
            solver_proc.terminate()
        self.solver_queue.clear()
        print(f"[INFO] Reset queue: terminated and cleared {queue_size} solvers")
    
    def check_ready_solvers(self):
        """Check how many solvers in queue are ready.
        
        Returns:
            int: Number of ready solvers
        """
        ready_count = 0
        for solver_proc in self.solver_queue:
            result = solver_proc.check_ready()
            if result is True:
                ready_count += 1
        return ready_count
    
    def check_first_solver_ready(self):
        """Check if the first solver has completed initialization (non-blocking).
        
        Returns:
            bool or None: True if first solver is ready, False if not ready or queue empty,
                         None if initialization failed
        """
        if len(self.solver_queue) == 0:
            print("[INFO] Queue is empty, no solver available")
            return False
        
        first_solver = self.solver_queue[0]
        result = first_solver.check_ready()
        
        if result is True:
            print(f"[INFO] ✓ First solver ({first_solver.robot_name}) is READY!")
            return True
        elif result is None:
            print(f"[ERROR] ✗ First solver ({first_solver.robot_name}) initialization failed!")
            return None
        else:
            print(f"[INFO] ⏳ First solver ({first_solver.robot_name}) status: {first_solver.status}")
            return False
    
    def get_queue_size(self):
        """Get current queue size.
        
        Returns:
            int: Current number of solvers in queue
        """
        return len(self.solver_queue)
    
    def get_status_info(self):
        """Get status information of all solvers in queue.
        
        Returns:
            list: List of dictionaries containing status info for each solver
        """
        info = []
        for i, solver_proc in enumerate(self.solver_queue):
            solver_proc.check_ready()
            info.append({
                'index': i,
                'robot_name': solver_proc.robot_name,
                'status': solver_proc.status
            })
        return info
    
    def __del__(self):
        """Destructor to ensure processes are properly cleaned up."""
        self.reset()


class SolverProcess:
    """Encapsulates management of a single IK solver process."""
    
    def __init__(self, robot_name, robot_dir, curobo_path, urdf_path, batch_num):
        """Initialize SolverProcess.
        
        Args:
            robot_name (str): Name of the robot
            robot_dir (str): Directory path of the robot
            curobo_path (str): Path to the curobo configuration file
            urdf_path (str): Path to the URDF file
            batch_num (int): Number of test configurations to generate
        """
        self.robot_name = robot_name
        self.robot_dir = robot_dir
        self.curobo_path = curobo_path
        self.urdf_path = urdf_path
        self.process = None
        self.conn = None
        self.batch_num = batch_num
        self.status = "NOT_READY"  # NOT_READY, INITIALIZING, READY, ERROR
        
    def start_async(self):
        """Asynchronously start solver process.
        
        Returns:
            bool: True if initialization started, False otherwise
        """
        try:
            args = {
                'robot_name': self.robot_name,
                'robot_dir': self.robot_dir,
                'curobo_path': self.curobo_path,
                'urdf_path': self.urdf_path,
                'batch_num': self.batch_num
            }
            
            # Create pipe and process
            parent_conn, child_conn = mp.Pipe()
            self.process = mp.Process(target=solver_process_worker, args=(child_conn, args))
            self.conn = parent_conn
            
            # Start process
            self.process.start()
            self.status = "INITIALIZING"
            
            print(f"[INFO] Started initializing IK solver for {self.robot_name} in background...")
            return True
            
        except Exception as e:
            print(f"[ERROR] Error starting process for {self.robot_name}: {str(e)}")
            self.status = "ERROR"
            return False
    
    def check_ready(self, timeout=0.1):
        """Check if solver has completed initialization.
        
        Args:
            timeout (float): Timeout for checking the pipe
            
        Returns:
            bool or None: True if READY, False if not ready, None if failed
        """
        if self.status == "READY":
            return True
        
        if self.status == "ERROR":
            return None
        
        if self.status == "NOT_READY":
            return False
        
        if self.status == "INITIALIZING":
            if self.conn and self.conn.poll(timeout):
                try:
                    msg = self.conn.recv()
                    if msg.get("status") == "READY":
                        self.status = "READY"
                        print(f"[INFO] ✓ {self.robot_name} IK solver initialization completed!")
                        return True
                    elif msg.get("status") == "ERROR":
                        self.status = "ERROR"
                        print(f"[ERROR] ✗ {self.robot_name} initialization failed: {msg.get('message')}")
                        return None
                except:
                    pass
        
        return False
    
    def send_command(self, cmd_dict, timeout=30):
        """Send command to solver process.
        
        Args:
            cmd_dict (dict): Dictionary containing the command
            timeout (int): Timeout for sending the command
            
        Returns:
            dict: Dictionary containing the result
        """
        if self.status != "READY":
            return {"error": "Solver not ready"}
        
        try:
            self.conn.send(cmd_dict)
            if self.conn.poll(timeout):
                return self.conn.recv()
            else:
                return {"error": "Timeout waiting for response"}
        except Exception as e:
            return {"error": str(e)}
    
    def terminate(self):
        """Terminate solver process."""
        if self.process and self.process.is_alive():
            if self.conn:
                try:
                    self.conn.send({"cmd": "exit"})
                    time.sleep(0.1)
                except:
                    pass
                self.conn.close()
            self.process.terminate()
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()


def solver_process_worker(conn, args):
    """IK solver worker function running in a separate process.
    
    Args:
        conn (multiprocessing.Pipe): Pipe connection to communicate with main process
        args (dict): Dictionary containing robot configuration paths
    """
    try:
        robot_name = args['robot_name']
        robot_dir = args['robot_dir']
        curobo_path = args['curobo_path']
        urdf_path = args['urdf_path']
        batch_num = args['batch_num']
        # Initialize IK solver
        tensor_args = TensorDeviceType()
        ik_config = IKSolverConfig.load_from_robot_config(
            curobo_path,
            None,
            num_seeds=32,
            self_collision_check=True,
            tensor_args=tensor_args,
            use_cuda_graph=True,
        )
        ik_solver = IKSolver(ik_config)
        
        # 5096个
        position = torch.zeros((batch_num, 3), device='cuda')
        quaternion = torch.tile(torch.tensor([1.0, 0.0, 0.0, 0.0], device='cuda'), (batch_num, 1))
        ik_solver.solve_batch(Pose(position, quaternion))
        
        # Send initialization complete signal
        conn.send({"status": "READY"})
        
        # Start command processing loop
        while True:
            try:
                msg = conn.recv()
                
                if msg["cmd"] == "augment":
                    test_configs = msg["test_configs"]
                    
                    # Ensure correct shape
                    cfgs = np.asarray(test_configs)
                    if cfgs.ndim == 1:
                        cfgs = cfgs.reshape(1, -1)
                    
                    if cfgs.shape[1] != 7:
                        conn.send({"error": f"Invalid config shape: {cfgs.shape}", "success": False})
                        continue
                    
                    device = torch.device("cuda")
                    total = cfgs.shape[0]
                    
                    shuffled_indices = np.random.permutation(total)
                    shuffled_cfgs = cfgs[shuffled_indices]
                    
                    success = False
                    
                    for start_idx in range(0, total, batch_num):
                        end_idx = min(start_idx + batch_num, total)
                        current_batch_cfgs = shuffled_cfgs[start_idx:end_idx]
                        current_batch_size = current_batch_cfgs.shape[0]
                        
                        if current_batch_size < batch_num:
                            fill_num = batch_num - current_batch_size
                            fill = np.tile(np.array([0,0,0,1,0,0,0], dtype=np.float32), (fill_num, 1))
                            padded_batch = np.vstack([current_batch_cfgs, fill])
                        else:
                            padded_batch = current_batch_cfgs
                        
                        positions = torch.tensor(padded_batch[:, 0:3], dtype=torch.float32, device=device)
                        quaternions = torch.tensor(padded_batch[:, 3:7], dtype=torch.float32, device=device)
                        goal = Pose(positions, quaternions)
                        result = ik_solver.solve_batch(goal)
                        
                        batch_success = result.success[:current_batch_size]
                        
                        # ``success`` and ``solution`` are [goal, return_seed, ...].
                        # Flattening nonzero coordinates mixes goal indices with
                        # seed indices (usually zero) and can select a failed goal.
                        if batch_success.ndim == 1:
                            batch_success = batch_success.unsqueeze(-1)
                        success_pairs = torch.nonzero(batch_success, as_tuple=False)
                        if success_pairs.numel() > 0:
                            # Try successful pairs in random order and explicitly
                            # re-check the selected q against CuRobo constraints.
                            pair_order = torch.randperm(
                                success_pairs.shape[0], device=success_pairs.device
                            )
                            joints_pos = None
                            for pair_idx in pair_order:
                                goal_idx, seed_idx = success_pairs[pair_idx].tolist()
                                q_home = result.solution[goal_idx, seed_idx]
                                if bool(ik_solver.check_valid(q_home.unsqueeze(0))[0].item()):
                                    joints_pos = q_home.detach().cpu().numpy().tolist()
                                    break

                            if joints_pos is not None:
                                output_path = os.path.join(robot_dir, "single_arm.urdf")
                                update_urdf_joint_and_visuals(urdf_path, output_path, joints_pos)
                                success = True
                                break
                        
                    if not success:
                        print(f"\033[31m[WARN] No valid IK solution found, do not augment\033[0m")
                        # output_path = os.path.join(robot_dir, "single_arm_default.urdf")
                        # update_urdf_joint_and_visuals(urdf_path, output_path, default=True)
                        # success = True
                    
                    conn.send({"success": success})
                
                elif msg["cmd"] == "exit":
                    conn.close()
                    break
                
                else:
                    conn.send({"error": f"Unknown command {msg['cmd']}"})
            
            except EOFError:
                break
            except Exception as e:
                conn.send({"error": str(e)})
                
    except Exception as e:
        conn.send({"status": "ERROR", "message": str(e)})
                
    except Exception as e:
        conn.send({"status": "ERROR", "message": str(e)})


def parse_vector(text):
    """Parse a space-separated string of numbers into a list of floats."""
    if text is None:
        return [0.0, 0.0, 0.0]
    return [float(x) for x in text.strip().split()]


def vector_to_string(vector):
    """Convert a vector to a space-separated string."""
    return ' '.join(str(x) for x in vector)


def update_urdf_joint_and_visuals(urdf_path, output_path, joints_pos=None, default=False):
    """Update URDF file with new joint positions.
    
    Args:
        urdf_path (str): Input URDF file path
        output_path (str): Output URDF file path
        joints_pos (list, optional): Joint positions. Required if default=False
        default (bool): Whether to use default joint positions (all zeros)
    """
    # Parse the URDF
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    joints = {}
    links = {}
    
    # Get all links
    all_links = root.findall('.//link')
    for link_elem in all_links:
        link_name = link_elem.get('name')
        links[link_name] = {
            'elem': link_elem,
            'visuals': link_elem.findall('./visual')
        }
    
    # Find all joint elements and collect joint numbers
    all_joints = root.findall('.//joint')
    joint_numbers = []
    joint_regex = re.compile(r"joint_([0-9]+)")
    
    for joint_elem in all_joints:
        joint_name = joint_elem.get('name')
        match = joint_regex.match(joint_name)
        if match:
            joint_num = int(match.group(1))
            joint_numbers.append(joint_num)
    
    # Sort joint numbers to get the actual joint indices
    joint_numbers = sorted(joint_numbers)
    max_joint_num = max(joint_numbers) if joint_numbers else -1
    
    # Handle default case or validate joints_pos
    if default:
        # Use default positions (all zeros)
        joints_pos = [0.0] * len(joint_numbers)
        joints_pos = np.array(joints_pos)
        print(f"[INFO] Using default joint positions (all zeros) for {len(joints_pos)} joints")
    else:
        if joints_pos is None:
            raise ValueError("joints_pos must be provided when default=False")
    
    # Collect joint information for existing joints only
    for i, joint_num in enumerate(joint_numbers):
        joint_name = f"joint_{joint_num}"
        joint_elem = root.find(f".//joint[@name='{joint_name}']")
        if joint_elem is None:
            print(f"[WARNING] Joint {joint_name} not found in URDF, skipping...")
            continue
        
        parent_elem = joint_elem.find('parent')
        child_elem = joint_elem.find('child')
        
        parent_link = parent_elem.get('link')
        child_link = child_elem.get('link')
        
        origin = joint_elem.find('origin')
        if origin is not None:
            xyz = parse_vector(origin.get('xyz', '0 0 0'))
            rpy = parse_vector(origin.get('rpy', '0 0 0'))
        else:
            # Create origin element if it doesn't exist
            origin = ET.SubElement(joint_elem, 'origin')
            origin.set('xyz', '0 0 0')
            origin.set('rpy', '0 0 0')
            xyz = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]
        
        axis_elem = joint_elem.find('axis')
        if axis_elem is not None:
            axis = parse_vector(axis_elem.get('xyz', '0 0 1'))
        else:
            axis = [0.0, 0.0, 1.0]
        
        joints[joint_name] = {
            'parent': parent_link,
            'child': child_link,
            'xyz': xyz.copy(),
            'rpy': rpy.copy(),
            'axis': axis.copy(),
            'joint_elem': joint_elem,
            'joint_index': i  # Index in the joints_pos array
        }
    
    # Update joint transforms
    for joint_num in joint_numbers:
        joint_name = f"joint_{joint_num}"
        
        joint_info = joints[joint_name]
        joint_index = joint_info['joint_index']
        
        # Get the axis for this joint (normalize it)
        axis = np.array(joint_info['axis'], dtype=float)
        axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-6 else np.array([0.0, 0.0, 1.0])
        
        # Create rotation matrix from axis-angle
        rot = tf3d.axangles.axangle2mat(axis, joints_pos[joint_index])
        
        # Get current joint RPY and convert to rotation matrix
        origin_elem = joint_info['joint_elem'].find('origin')
        joint_rpy = parse_vector(origin_elem.get('rpy', '0 0 0'))
        joint_rot = tf3d.euler.euler2mat(joint_rpy[0], joint_rpy[1], joint_rpy[2])
        
        # Apply the joint rotation
        final_rot = np.dot(joint_rot, rot)
        
        # Convert back to RPY and update URDF
        new_rpy = tf3d.euler.mat2euler(final_rot)
        origin_elem.set('rpy', vector_to_string(new_rpy))
    
    # Write the updated URDF
    tree.write(output_path, encoding='utf-8', xml_declaration=True)
