"""URDF augmentation utilities for random joint configurations.

USAGE:
------
Main function: `augment_without_collison(input_urdf_path, output_urdf_path)`

Example:
    from this_module import augment_without_collison
    augment_without_collison('path/to/input.urdf', 'path/to/output.urdf')

Applies random joint positions (sampled from [-π, π]) to URDF joints and saves 
the augmented file. Requires 'config.yml' with 'dof' field in the same directory.
"""

import os
import re
import time
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import transforms3d as tf3d
import xml.etree.ElementTree as ET
import yaml


def load_yaml_as_dict(path: Union[str, Path]) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)  # 可能返回 None / dict / list / 其他
    if data is None:
        return {}  # 空文件或全是注释
    if isinstance(data, dict):
        return data
    return {}


def parse_vector(text: str) -> List[float]:
    if text is None:
        return [0.0, 0.0, 0.0]
    return [float(x) for x in text.strip().split()]

def vector_to_string(vector: List[float]) -> str:
    # Convert a vector to a space-separated string.
    return ' '.join(str(x) for x in vector)


def save_augmented_tree(tree: ET.ElementTree, output_path: str) -> None:
    """Write the augmented URDF tree to disk.
    
    Args:
        tree: ElementTree object containing the augmented URDF
        output_path: Full path where the URDF file should be saved
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding='utf-8', xml_declaration=True)


def get_robot_names(robot_dir: str) -> List[str]:
    # Get all robot folder names in the given directory.
    path = Path(robot_dir)
    robot_names = [p.name for p in path.iterdir() if p.is_dir()]
    return sorted(robot_names, key=lambda x: int(x.replace("robo", "")))


def augment_without_collison(input_urdf_path: str, output_urdf_path: str) -> ET.ElementTree:
    """Generate an augmented URDF file with random joint configurations.
    
    This function reads a URDF file, applies random joint positions to all
    revolute/continuous joints found in the file, and saves the augmented
    URDF to the specified output path.
    
    Args:
        input_urdf_path: Path to the input URDF file to be augmented
        output_urdf_path: Path where the augmented URDF file will be saved

    """
    # Validation
    if not Path(input_urdf_path).exists():
        raise FileNotFoundError(f"Input URDF file not found: {input_urdf_path}")
    
    # Determine the number of DOF from the URDF
    tree = ET.parse(input_urdf_path)
    root = tree.getroot()
    
    # Count only joint_N pattern revolute and continuous joints
    joint_count = 0
    joint_regex = re.compile(r"joint_([0-9]+)")
    
    for joint_elem in root.findall('.//joint'):
        joint_name = joint_elem.get('name')
        joint_type = joint_elem.get('type', '')
        
        # Only count joints that match joint_N pattern AND are movable
        if (joint_type in ['revolute', 'continuous'] and 
            joint_regex.match(joint_name)):
            joint_count += 1
    
    # Generate random joint positions in range [-π, π]
    random_joint_pos = np.random.rand(joint_count) * 2 * np.pi - np.pi
    
    # Update URDF with random joint positions
    augmented_tree = update_urdf_joint_and_visuals(
        input_urdf_path, 
        joints_pos=random_joint_pos
    )
    
    # Save the augmented URDF
    save_augmented_tree(augmented_tree, output_urdf_path)


def update_urdf_joint_and_visuals(urdf_path: str, joints_pos: List[float] = None, default: bool = False) -> ET.ElementTree:
    """Update URDF file with new joint positions.
    
    Args:
        urdf_path: Input URDF file path
        joints_pos: Joint positions. Required if default=False
        default: Whether to use default joint positions (all zeros)
        
    Returns:
        Updated ElementTree object
        
    Raises:
        ValueError: If joints_pos is None when default=False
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
    
    return tree

