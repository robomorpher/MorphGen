from curobo.types.math import Pose as CuroboPose
import time
from curobo.types.robot import JointState
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig, PoseCostMetric
# cuRobo
from curobo.types.base import TensorDeviceType
from curobo.types.robot import RobotConfig
from curobo.util_file import get_robot_configs_path, join_path, load_yaml
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

import torch
import yaml
import transforms3d as t3d
import numpy as np
from curobo.util import logger
logger.setup_logger(level="error", logger_name="curobo")

class PoseObj:
    def __init__(self, p, q):
        self.p = list(map(float, p))
        self.q = list(map(float, q))

class CuRoboMotionPlanner:
    def __init__(self, robot_origin_pose, all_joints_names, batch_size=5, yml_path=None, scene=None):
        super().__init__()
        
        if yml_path != None:    
            self.yml_path = yml_path
        else:
            raise ValueError("[Planner.py]: CuroboPlanner yml_path is None!")
        self.robot_origin_pose = robot_origin_pose
        self.all_joints_names = np.array(all_joints_names)
        self.batch_size = batch_size
        
        # translate from baselink to arm's base
        with open(self.yml_path, 'r') as f:
            yml_data = yaml.safe_load(f)
        self.urdf_path = yml_data['robot_cfg']['kinematics']['urdf_path']
        self.base_link = yml_data['robot_cfg']['kinematics']['base_link']
        self.ee_link = yml_data['robot_cfg']['kinematics']['ee_link']
        self.tensor_args = TensorDeviceType()        
        
        robot_cfg = RobotConfig.from_basic(self.urdf_path, self.base_link, self.ee_link, self.tensor_args)
        ik_config = IKSolverConfig.load_from_robot_config(
                                            robot_cfg,
                                            None,
                                            num_seeds=20,
                                            self_collision_check=True,
                                            self_collision_opt=True,
                                            tensor_args=self.tensor_args,
                                            use_cuda_graph=True
                                        )
        self.ik_solver = IKSolver(ik_config)
        
        # motion generation
        world_config = {
                "cuboid": {
                    "table": {
                        "dims": [0.7, 1.2, 0.02],  # x, y, z
                        "pose": [100, 0.0, -0.06, 1.0, 0.0, 0.0, 0.0],  # x, y, z, qw, qx, qy, qz
                    },
                }
            }
        motion_gen_config = MotionGenConfig.load_from_robot_config(
            self.yml_path,
            world_config,
            interpolation_dt=1/100,
            maximum_trajectory_dt=5.0,
        )
        self.motion_gen = MotionGen(motion_gen_config)
        # self.motion_gen.warmup(batch=self.batch_size)
        
        self.last_desired_joints_pos = np.zeros(len(self.all_joints_names))
            
        
    def plan_traj(self, curr_joint_pos, target_gripper_pose, constraint=None, arms_tag=None, task_name=None):
        
        # transformation from world to arm's base
        # world_base_pose = np.concatenate([np.array(self.robot_origin_pose.p), \
        #                                 np.array(self.robot_origin_pose.q)])
        # world_target_pose = np.concatenate([np.array(target_gripper_pose.p), \
        #                                 np.array(target_gripper_pose.q)])
        # target_pose_p, target_pose_q = \
        #     self._trans_from_world_to_base(world_base_pose, world_target_pose)
        # target_pose_p[0] += self.frame_bias[0]
        # target_pose_p[1] += self.frame_bias[1]
        # target_pose_p[2] += self.frame_bias[2]
        
        if not hasattr(target_gripper_pose, 'p') or not hasattr(target_gripper_pose, 'q'):
            if len(target_gripper_pose) == 7:
                target_gripper_pose = PoseObj(target_gripper_pose[:3], target_gripper_pose[3:])
            else:
                raise ValueError(f"[Planner.py] Func(plan_curobo): target_gripper_pose should have attributes 'p' and 'q', or be a list of length 7, got {target_gripper_pose}")
        # ik
        goal_pose_of_gripper = CuroboPose.from_list(target_gripper_pose.p + target_gripper_pose.q)
        joint_angles = curr_joint_pos
        cur_Pose = self.ik_solver.fk(torch.tensor(joint_angles, dtype=torch.float32).cuda().reshape(1, -1))
        start_joint_states = JointState.from_position(
                                        torch.tensor(joint_angles, dtype=torch.float32).cuda().reshape(1, -1),
                                        joint_names=self.all_joints_names)
        # plan
        c_start_time = time.time()
        plan_config = MotionGenPlanConfig(max_attempts=10)
        if constraint is not None:
            pose_cost_metric = PoseCostMetric(
                hold_partial_pose=True,
                hold_vec_weight=self.motion_gen.tensor_args.to_device(constraint)
            )
            plan_config.pose_cost_metric = pose_cost_metric
        result = self.motion_gen.plan_single(
            start_joint_states, 
            goal_pose_of_gripper, 
            plan_config
        )
        c_time = time.time() - c_start_time
        # print(f"[Planner.py] Func(plan_curobo): Planning time: {c_time:.3f}s")
        
        # output
        logger = False
        res_result = dict()
        if result.success.item() == False:
            if logger:
                task_info = f" (Task: {task_name})" if task_name else ""
                print(f"[Planner.py] Func(plan_curobo): plan failed{task_info}, status: \033[31m{result.status}\033[0m")
                print("[Planner.py] Func(plan_curobo): target_pose: ", target_gripper_pose.p, target_gripper_pose.q)
                print("[Planner.py] Func(plan_curobo): current_pose: ", cur_Pose.ee_position.cpu().numpy()[0], cur_Pose.ee_quaternion.cpu().numpy()[0])
            res_result['status'] = "Fail"
            res_result['error'] = str(result.status)
            return res_result
        else:
            res_result['status'] = "Success"
            res_result['position'] = np.array(result.interpolated_plan.position.to('cpu'))
            res_result['velocity'] = np.array(result.interpolated_plan.velocity.to('cpu'))
            self.last_desired_joints_pos = res_result['position'][-1].tolist()
            actual_pose = self.ik_solver.fk(torch.tensor(self.last_desired_joints_pos, dtype=torch.float32).cuda().reshape(1, -1))
            if logger:
                print("[Planner.py] Func(plan_curobo): desired target_pose: ", target_gripper_pose.p, target_gripper_pose.q)
                print("[Planner.py] Func(plan_curobo): actual target_pose: ", actual_pose.ee_position.cpu().numpy()[0], actual_pose.ee_quaternion.cpu().numpy()[0])
            return res_result
        
    def plan_batch(self, curr_joint_pos, target_gripper_poses, constraint=None, arms_tag=None, task_name=None):
        
        if target_gripper_poses.shape[0] != self.batch_size:
            raise ValueError(f"[Planner.py] Func(plan_curobo): target_gripper_poses length should be {self.batch_size}, got {target_gripper_poses.shape[0]}")
        poses_cuda = torch.tensor(target_gripper_poses, dtype=torch.float32).cuda()
        goal_pose_of_gripper = CuroboPose(poses_cuda[:, :3], poses_cuda[:, 3:])
        
        # ik
        joint_angles = [curr_joint_pos.tolist()] * self.batch_size
        start_joint_states = JointState.from_position(
                                        torch.tensor(joint_angles, dtype=torch.float32).cuda(),
                                        joint_names=self.all_joints_names)
        # plan
        plan_config = MotionGenPlanConfig(max_attempts=10)
        result = self.motion_gen.plan_batch(
            start_joint_states, 
            goal_pose_of_gripper, 
            plan_config
        )
        
        # output
        res_result = dict()
        success_array = result.success.cpu().numpy()
        status_array = np.array(["Success" if s else "Failure" for s in success_array], dtype=object)
        res_result["status"] = status_array
        res_result["success_rate"] = np.mean(success_array)
        return res_result
        
    def IK(self, curr_joint_pos, target_gripper_pose, constraint=None, arms_tag=None):
        # ik
        target_poses = np.array(target_gripper_pose)
        target_position = target_gripper_pose[:,:3]
        target_quaternion = target_gripper_pose[:,3:]
        goal_poses = CuroboPose(torch.tensor(target_position, dtype=torch.float32).cuda(), torch.tensor(target_quaternion, dtype=torch.float32).cuda())
        result = self.ik_solver.solve_batch(goal_poses)
        success_count = torch.sum(result.success).item()
        total_count = result.success.numel()
        success_rate = success_count / total_count
        res_result = {}
        res_result['success_rate'] = success_rate
        res_result['solutions'] = result.solution.cpu().numpy()
        res_result['status'] = result.success
        return res_result
    
    def plan_grippers(self, now_val, target_val):
        step_n = 200
        dis_val = target_val - now_val
        step = dis_val / step_n
        res={}
        vals = np.linspace(now_val, target_val, step_n)
        res['step_n'] = step_n
        res['step'] = step
        res['result'] = vals
        return res

    def plan_joint(
        self,
        start_joint_pos,
        goal_joint_pos,
    ):
        # start_joint_state = self._build_joint_state(start_joint_pos)
        # goal_joint_state = self._build_joint_state(goal_joint_pos)
        start_joint_state = JointState.from_position(
            torch.tensor(start_joint_pos, dtype=torch.float32).cuda().reshape(1, -1),
            joint_names=self.all_joints_names
        )
        goal_joint_state = JointState.from_position(
            torch.tensor(goal_joint_pos, dtype=torch.float32).cuda().reshape(1, -1),
            joint_names=self.all_joints_names
        )

        plan_config = MotionGenPlanConfig(max_attempts=10)
        result = self.motion_gen.plan_single_js(
            start_state=start_joint_state,
            goal_state=goal_joint_state,
            plan_config=plan_config,
        )
        res_result = dict()
        if not result.success.item():
            res_result["status"] = "Fail"
            return res_result
        interpolated_plan = result.get_interpolated_plan()
        res_result["status"] = "Success"
        res_result["position"] = np.array(interpolated_plan.position.to("cpu"))
        res_result["velocity"] = np.array(interpolated_plan.velocity.to("cpu"))
        res_result["acceleration"] = np.array(interpolated_plan.acceleration.to("cpu"))
        res_result["dt"] = float(result.interpolation_dt)
        return res_result

    def _build_joint_state(self, joint_pos):
        joint_vel = np.zeros_like(joint_pos)
        device = self.motion_gen.tensor_args.device
        joint_pos_tensor = torch.as_tensor(
            joint_pos, dtype=torch.float32, device=device
        ).reshape(1, -1)
        joint_vel_tensor = torch.as_tensor(
            joint_vel, dtype=torch.float32, device=device
        ).reshape(1, -1)
        joint_acc_tensor = torch.zeros_like(joint_pos_tensor)
        joint_jerk_tensor = torch.zeros_like(joint_pos_tensor)
        return JointState(
            position=joint_pos_tensor,
            velocity=joint_vel_tensor,
            acceleration=joint_acc_tensor,
            joint_names=self.all_joints_names,
            jerk=joint_jerk_tensor,
        )



    def _trans_from_world_to_base(self, base_pose, target_pose):
        # transform target pose from world frame to base frame
        # base_pose: np.array([x, y, z, qw, qx, qy, qz])
        # target_pose: np.array([x, y, z, qw, qx, qy, qz])
        base_p, base_q = base_pose[0:3], base_pose[3:]
        target_p, target_q = target_pose[0:3], target_pose[3:]
        rel_p = target_p - base_p
        wRb= t3d.quaternions.quat2mat(base_q)
        wRt = t3d.quaternions.quat2mat(target_q)
        result_p = wRb.T @ rel_p
        result_q = t3d.quaternions.mat2quat(wRb.T @ wRt)
        return result_p, result_q
    