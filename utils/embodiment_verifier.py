from curobo_motion_planner import CuRoboMotionPlanner
import numpy as np
import os
import yaml
import multiprocessing as mp
import time
from collections import deque
import threading

try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass


class Embodiment_Verifier:
    def __init__(self, queue_len=5, 
                 robot_path="embodiments/random_urdf", 
                 success_threshold=0.8,
                 check_batch_size=5,
                 timeout=5):
        """Initialize the embodiment verifier.

        Args:
            queue_len (int): Maximum queue length, defaults to 2.
            path (str): Root path for loading robotic arms, defaults to "embodiments/random_urdf".
        """
        self.queue_len = queue_len
        self.path = robot_path
        self.success_threshold = success_threshold
        self.planner_queue = deque(maxlen=queue_len) 
        self.timeout = timeout
        self.check_batch_size = check_batch_size
        
    def push(self, robot_name="robo0"):
        """Asynchronously add new robotic arm to queue.

        Args:
            robot_name (str): Robot name, corresponding to folder name under path, defaults to "robo0".

        Returns:
            bool: True if initialization started, False if queue is full or file error.
        """
        # Check if queue is full
        if len(self.planner_queue) >= self.queue_len:
            print(f"[WARNING] Queue is full (max size: {self.queue_len})")
            return False
        
        # Build robot path
        robot_dir = os.path.join(self.path, robot_name)
        curobo_path = os.path.abspath(os.path.join(robot_dir, "curobo.yml"))
        
        if not os.path.exists(curobo_path):
            print(f"[ERROR] curobo.yml not found at {curobo_path}")
            return False
        
        # Create and start planner process
        planner_proc = PlannerProcess(robot_name, curobo_path, self.check_batch_size)
        if planner_proc.start_async():
            self.planner_queue.append(planner_proc)
            print(f"[INFO] Added {robot_name} to queue. Queue size: {len(self.planner_queue)}")
            return True
        else:
            return False
    
    def pop(self):
        """Pop the first planner from queue.

        Returns:
            tuple: (success, result) where:
                - If success=True, result is PlannerProcess object
                - If success=False, result is error message string
        """
        # Check if queue is empty
        if len(self.planner_queue) == 0:
            error_msg = "Cannot pop: Queue is empty, no planner available"
            print(f"\033[33m[WARN] {error_msg}\033[0m")
            return False, error_msg
        
        # Check if the first planner has completed initialization
        first_planner = self.planner_queue[0]
        first_planner.check_ready()  # Update status
        
        if first_planner.status != "READY":
            error_msg = f"Cannot pop: First planner ({first_planner.robot_name}) is not ready yet (status: {first_planner.status})"
            print(f"\033[33m[WARN] {error_msg}\033[0m")
            return False, error_msg
        
        # First planner is ready, can pop
        planner_proc = self.planner_queue.popleft()
        print(f"[INFO] Successfully popped {planner_proc.robot_name} from queue. Remaining size: {len(self.planner_queue)}")
        return True, planner_proc
    
    def reset(self):
        """Clear all queue and terminate processes."""
        queue_size = len(self.planner_queue)
        if queue_size == 0:
            print(f"[INFO] Queue is empty. Reset not required")

        for planner_proc in self.planner_queue:
            planner_proc.terminate()
        self.planner_queue.clear()
        print(f"[INFO] Reset queue: terminated and cleared {queue_size} planners")
    
    def check_ready_planners(self):
        """Check how many planners in queue are ready.

        Returns:
            int: Number of ready planners.
        """
        ready_count = 0
        for planner_proc in self.planner_queue:
            result = planner_proc.check_ready()
            if result is True:  # Only count truly ready ones
                ready_count += 1
        return ready_count
    
    def check_first_planner_ready(self):
        """Check if the first planner has completed initialization (non-blocking).

        Returns:
            bool or None: True if first planner is ready, False if not ready or queue empty, 
                         None if initialization failed.
        """
        if len(self.planner_queue) == 0:
            print("[INFO] Queue is empty, no planner available")
            return False
        
        first_planner = self.planner_queue[0]
        result = first_planner.check_ready()
        
        if result is True:
            print(f"[INFO] ✓ First planner ({first_planner.robot_name}) is READY!")
            return True
        elif result is None:
            print(f"[ERROR] ✗ First planner ({first_planner.robot_name}) initialization failed!")
            return None
        else:
            print(f"[INFO] ⏳ First planner ({first_planner.robot_name}) status: {first_planner.status}")
            return False
    
    def verifier_robot(self, planner_proc, target_poses):
        """Verify specified planner (static method).

        Args:
            planner_proc (PlannerProcess): PlannerProcess object to verify.
            target_poses (numpy.ndarray): Target pose list, 2D numpy array, shape (N, 7), 
                                        each row is [x,y,z,qw,qx,qy,qz].

        Returns:
            bool: True if verification passes, False if verification fails.
        """
        if planner_proc is None:
            print("[ERROR] planner_proc is None")
            return False
        
        # Check target_poses shape
        if len(target_poses.shape) != 2 or target_poses.shape[1] != 7:
            print(f"[ERROR] target_poses should be shape (N, 7), got {target_poses.shape}")
            return False
        
        # Wait for planner to be ready
        start_time = time.time()
        while time.time() - start_time < self.timeout:
            if planner_proc.check_ready():
                break
            time.sleep(0.5)
        else:
            print(f"[ERROR] {planner_proc.robot_name} not ready for verification (timeout)")
            return False
        
        try:
            # Get joint names and initialize zero curr_joint_pos
            joint_names = planner_proc.joint_names
            curr_joint_pos = np.zeros(len(joint_names), dtype=np.float32)
            
            # Send plan_batch command
            cmd = {
                "cmd": "plan_batch",
                "qpos": curr_joint_pos,
                "target_poses": target_poses
            }
            
            result = planner_proc.send_command(cmd, timeout=self.timeout)
            
            if "error" in result:
                print(f"[ERROR] Error during verification: {result['error']}")
                return False
            
            # Check if success_rate is greater than threshold
            success_rate = result.get('success_rate', 0.0)
            if success_rate > self.success_threshold:
                print(f"\033[92m[INFO] {planner_proc.robot_name} verification passed: success_rate = {success_rate:.3f}, threshold = {self.success_threshold}\033[0m")
                return True
            else:
                print(f"\033[31m[INFO] {planner_proc.robot_name} verification failed: success_rate = {success_rate:.3f}, threshold = {self.success_threshold}\033[0m")
                return False
                
        except Exception as e:
            print(f"[ERROR] Error during robot verification: {str(e)}")
            return False
    
    
    def get_queue_size(self):
        """Get current queue size.

        Returns:
            int: Current number of planners in queue.
        """
        return len(self.planner_queue)
    
    def get_status_info(self):
        """Get status information of all planners in queue.

        Returns:
            list: List of dictionaries containing status info for each planner.
                 Each dict contains keys: 'index', 'robot_name', 'status'.
        """
        info = []
        for i, planner_proc in enumerate(self.planner_queue):
            planner_proc.check_ready()  # Update status
            info.append({
                'index': i,
                'robot_name': planner_proc.robot_name,
                'status': planner_proc.status
            })
        return info
    
    def __del__(self):
        """Destructor to ensure processes are properly cleaned up."""
        self.reset()


class PlannerProcess:
    """Encapsulates management of a single planner process."""
    
    def __init__(self, robot_name, curobo_path, check_batch_size=5):
        """Initialize PlannerProcess.

        Args:
            robot_name (str): Name of the robot.
            curobo_path (str): Path to the curobo configuration file.
        """
        self.robot_name = robot_name
        self.curobo_path = curobo_path
        self.process = None
        self.conn = None
        self.status = "NOT_READY"  # NOT_READY, INITIALIZING, READY, ERROR
        self.joint_names = None
        self.check_batch_size = check_batch_size
    
    def start_async(self):
        """Asynchronously start planner process.

        Returns:
            bool: True if initialization started, False otherwise.
        """
        try:
            # Read configuration file
            with open(self.curobo_path, 'r') as f:
                curobo_config = yaml.safe_load(f)
                joint_names = curobo_config.get('robot_cfg', {}).get('kinematics', {}).get('cspace', {}).get('joint_names', [])
            
            if not joint_names:
                self.status = "ERROR"
                return False
            
            # Create robot origin pose (using dictionary instead of dynamic class to avoid pickle issues)
            robot_origin_pose = {
                'p': [0, -0.45, 0.75], 
                'q': [0.707107, 0, 0, 0.707107]
            }
            
            args = {
                'robot_origin_pose': robot_origin_pose,
                'joint_names': joint_names,
                'yml_path': self.curobo_path,
                'batch_size': self.check_batch_size
            }
            
            # Create pipe and process
            parent_conn, child_conn = mp.Pipe()
            self.process = mp.Process(target=planner_process_worker, args=(child_conn, args))
            self.conn = parent_conn
            self.joint_names = joint_names
            
            # Start process
            self.process.start()
            self.status = "INITIALIZING"
            
            print(f"[INFO] Started initializing {self.robot_name} in background...")
            return True
            
        except Exception as e:
            print(f"[ERROR] Error starting process for {self.robot_name}: {str(e)}")
            self.status = "ERROR"
            return False
    
    def check_ready(self, timeout=0.1):
        """Check if planner has completed initialization.

        Args:
            timeout (float): Timeout for checking the pipe, defaults to 0.1.

        Returns:
            bool or None: True if READY, False if not ready (still initializing), None if initialization failed.
        """
        # If already READY, return True directly
        if self.status == "READY":
            return True
        
        # If ERROR status, return None to indicate failure
        if self.status == "ERROR":
            return None
        
        # If NOT_READY status, return False
        if self.status == "NOT_READY":
            return False
        
        # Only check pipe messages if status is INITIALIZING
        if self.status == "INITIALIZING":
            if self.conn and self.conn.poll(timeout):
                try:
                    msg = self.conn.recv()
                    if msg.get("status") == "READY":
                        self.status = "READY"
                        print(f"[INFO] ✓ {self.robot_name} initialization completed!")
                        return True
                    elif msg.get("status") == "ERROR":
                        self.status = "ERROR"
                        print(f"[ERROR] ✗ {self.robot_name} initialization failed: {msg.get('message')}")
                        return None
                except:
                    pass
        
        return False  # Still initializing
    
    def send_command(self, cmd_dict, timeout=30):
        """Send command to planner process.

        Args:
            cmd_dict (dict): Dictionary containing the command.
            timeout (int): Timeout for sending the command, defaults to 30.

        Returns:
            dict: Dictionary containing the result of the command.
        """
        if self.status != "READY":
            return {"error": "Planner not ready"}
        
        try:
            self.conn.send(cmd_dict)
            if self.conn.poll(timeout):
                return self.conn.recv()
            else:
                return {"error": "Timeout waiting for response"}
        except Exception as e:
            return {"error": str(e)}
    
    def terminate(self):
        """Terminate planner process."""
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

def planner_process_worker(conn, args):
    """Planner worker function running in a separate process.

    Args:
        conn (multiprocessing.Pipe): Pipe connection to communicate with the main process.
        args (dict): Dictionary containing robot_origin_pose, joint_names, yml_path, etc.
    """
    try:
        # Initialize planner in the process
        robot_origin_pose_dict = args['robot_origin_pose']
        joint_names = args['joint_names'] 
        yml_path = args['yml_path']
        batch_size = args['batch_size']
        # Recreate Pose object in child process (avoid pickle issues)
        robot_origin_pose = type('Pose', (), {
            'p': robot_origin_pose_dict['p'], 
            'q': robot_origin_pose_dict['q']
        })
        
        # This will take about 10 seconds to initialize
        planner = CuRoboMotionPlanner(robot_origin_pose, 
                                      joint_names, 
                                      batch_size=batch_size, 
                                      yml_path=yml_path)
        
        # Send initialization complete signal
        conn.send({"status": "READY"})
        
        # Start command processing loop
        while True:
            try:
                msg = conn.recv()
                
                if msg["cmd"] == "plan_batch":
                    result = planner.plan_batch(
                        msg["qpos"],
                        msg["target_poses"],
                        constraint=msg.get("constraint", None),
                        arms_tag=msg.get("arms_tag", None),
                        task_name=msg.get("task_name", None)
                    )
                    conn.send(result)
                
                elif msg["cmd"] == "plan_traj":
                    result = planner.plan_traj(
                        msg["qpos"],
                        msg["target_pose"],
                        constraint=msg.get("constraint", None),
                        arms_tag=msg.get("arms_tag", None),
                        task_name=msg.get("task_name", None)
                    )
                    conn.send(result)
                
                elif msg["cmd"] == "plan_grippers":
                    result = planner.plan_grippers(
                        msg["now_val"],
                        msg["target_val"],
                    )
                    conn.send(result)
                
                elif msg["cmd"] == "get_joint_names":
                    conn.send({"joint_names": planner.all_joints_names})
                
                elif msg["cmd"] == "reset":
                    planner.motion_gen.reset(reset_seed=True)
                    conn.send("ok")
                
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


# Example usage
if __name__ == "__main__":
    # Create verifier
    verifier = Embodiment_Verifier(queue_len=3, 
                                   path="embodiments/random_urdf",
                                   check_batch_size=5,
                                   timeout=5)
    
    # Asynchronously add robots (will not block)
    verifier.push("robo0")
    verifier.push("robo1")
    
    # Check ready status
    print("[INFO] Waiting for planners to initialize...")
    while verifier.check_ready_planners() < 2:
        time.sleep(1)
        print(f"[INFO] Ready planners: {verifier.check_ready_planners()}/2")
    
    # Try to pop the first planner
    success, result = verifier.pop()
    if success:
        planner = result
        print(f"[INFO] Successfully got planner: {planner.robot_name}")
        
        # Verify the first robot in the queue (using static method)
        target_poses = np.array([
            [0.5, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0],
            [0.3, 0.2, 0.7, 1.0, 0.0, 0.0, 0.0],
            [0.3, 0.2, 0.7, 1.0, 0.0, 0.0, 0.0],
            [0.3, 0.2, 0.7, 1.0, 0.0, 0.0, 0.0],
            [0.3, 0.2, 0.7, 1.0, 0.0, 0.0, 0.0]
        ])
        verification_success = Embodiment_Verifier.verifier_robot(
            planner_proc=planner,
            target_poses=target_poses
        )
        
        planner.terminate()
    else:
        print(f"[ERROR] Could not get planner: {result}")
    
    status_info = verifier.get_status_info()
    print(f"[INFO] Queue status: {status_info}")
    verifier.reset()