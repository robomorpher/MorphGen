import math
import xml.etree.ElementTree as ET
from collections import defaultdict, deque

import numpy as np


def normalize_joint_axes(urdf_file, output_file=None):
    """
    Transform all joint axes in a URDF to [0,0,1] while maintaining equivalent
    kinematics by adjusting joint origins and link visual/collision elements.
    
    Args:
        urdf_file (str): Path to the input URDF file
        output_file (str, optional): Path to save the transformed URDF. If None, returns the modified XML.
        
    Returns:
        ET.Element: The transformed URDF XML root element
    """
    # Parse the URDF
    tree = ET.parse(urdf_file)
    root = tree.getroot()
    
    # Build the robot kinematic tree
    link_children = defaultdict(list)  # Map from parent link name to list of child joints
    joint_map = {}  # Map from joint name to joint element
    link_map = {}   # Map from link name to link element
    
    # Fill the maps
    for link in root.findall('.//link'):
        link_name = link.get('name')
        link_map[link_name] = link
    
    for joint in root.findall('.//joint'):
        joint_name = joint.get('name')
        joint_map[joint_name] = joint
        
        parent = joint.find('parent')
        child = joint.find('child')
        
        if parent is not None and child is not None:
            parent_link = parent.get('link')
            child_link = child.get('link')
            link_children[parent_link].append((joint_name, child_link))
    
    link_parent_joint = {}
    for j in joint_map.values():
        p = j.find('parent')
        c = j.find('child')
        if p is None or c is None:
            continue
        child_link = c.get('link')
        link_parent_joint[child_link] = j
    
    # Get the root link (link with no parent)
    all_child_links = set()
    for children in link_children.values():
        for _, child_link in children:
            all_child_links.add(child_link)
    
    all_links = set(link_map.keys())
    root_links = all_links - all_child_links
    
    if len(root_links) != 1:
        print(f"Warning: Expected 1 root link, found {len(root_links)}: {root_links}")
    
    # Process joints in a breadth-first manner to ensure proper propagation
    queue = deque([(root_link, None, np.eye(4)) for root_link in root_links])
    
    # Matrix to transform from joint coordinates to world coordinates (for each link)
    link_world_transforms = {root_link: np.eye(4) for root_link in root_links}
    
    last_elem = None
    
    # Process the tree breadth-first
    while queue:
        parent_link, parent_joint, parent_correction = queue.popleft()
        
        # Process all child joints of this link
        for joint_name, child_link in link_children.get(parent_link, []):
            joint = joint_map[joint_name]
            
            # Skip fixed joints that don't have axes
            if joint.get('type') == 'fixed':
                # ---- parse this fixed joint's transform T_fixed ----
                print(f"Processing fixed joint {joint_name}")
                origin = joint.find('origin')
                if origin is None:
                    origin = ET.SubElement(joint, 'origin')
                    origin.set('rpy', '0 0 0')
                    origin.set('xyz', '0 0 0')
                rpy_vals = [float(x) for x in origin.get('rpy', '0 0 0').split()]
                xyz_vals = [float(x) for x in origin.get('xyz', '0 0 0').split()]
                R_fixed = euler_to_rotation_matrix(*rpy_vals)
                p_fixed = np.array(xyz_vals)

                # ---- find the nearest upstream (non-fixed) parent joint of THIS fixed ----
                parent_link_name = joint.find('parent').get('link')
                up_joint = link_parent_joint.get(parent_link_name, None)

                # climb over consecutive fixed parents
                while up_joint.get('type') == 'fixed':
                    parent_link_name = up_joint.find('parent').get('link')
                    up_joint = link_parent_joint.get(parent_link_name, None)
                    

                if up_joint is not None:
                    # ---- merge: T_up_new = T_up_old @ T_fixed ----
                    up_origin = up_joint.find('origin')
                    if up_origin is None:
                        up_origin = ET.SubElement(up_joint, 'origin')
                        up_origin.set('rpy', '0 0 0')
                        up_origin.set('xyz', '0 0 0')
                    up_rpy_vals = [float(x) for x in up_origin.get('rpy', '0 0 0').split()]
                    up_xyz_vals = [float(x) for x in up_origin.get('xyz', '0 0 0').split()]
                    R_up = euler_to_rotation_matrix(*up_rpy_vals)
                    p_up = np.array(up_xyz_vals)

                    R_new = R_up @ R_fixed
                    p_new = R_up @ p_fixed + p_up

                    new_r, new_p, new_y = rotation_matrix_to_euler(R_new)
                    up_origin.set('rpy', f"{new_r} {new_p} {new_y}")
                    up_origin.set('xyz', f"{p_new[0]} {p_new[1]} {p_new[2]}")

                    # ---- rewire tree to skip this fixed joint ----
                    # make the upstream joint directly point to this fixed's child
                    fixed_child_link = joint.find('child').get('link')
                    up_joint.find('child').set('link', fixed_child_link)

                    # update the in-memory index so BFS sees the new edge
                    # remove (this fixed) from link_children[parent_link_name]
                    lst = link_children.get(parent_link_name, [])
                    link_children[parent_link_name] = [(jn, cl) for (jn, cl) in lst if jn != joint_name]
                    # add the new edge for upstream joint
                    up_name = up_joint.get('name')
                    # replace old child with new child in the list
                    link_children[parent_link_name] = [
                        (up_name, fixed_child_link) if (jn == up_name) else (jn, cl)
                        for (jn, cl) in link_children[parent_link_name]
                    ]

                    # also refresh the parent pointer map for the new child
                    link_parent_joint[fixed_child_link] = up_joint
                    
                    root.remove(joint)
                    joint_map.pop(joint_name, None)
                    
                    if not link_children.get(parent_link_name):
                        link_elem = link_map.get(parent_link_name)
                        if link_elem is not None:
                            root.remove(link_elem)
                            link_map.pop(parent_link_name, None)
                    
                    # propagate the correction matrix unchanged
                    child_correction = parent_correction
                    queue.append((child_link, joint_name, child_correction))
                    continue
                else:
                    # No upstream joint (we hit the tree root). In this case we keep the fixed as identity.
                    raise ValueError(f"No upstream joint found for {joint_name}")

            # Get joint axis
            axis_elem = joint.find('axis')
            if axis_elem is None or axis_elem.get('xyz') is None:
                # If no axis, treat as fixed joint
                child_correction = parent_correction
                queue.append((child_link, joint_name, child_correction))
                continue
            
            # Parse axis
            axis_xyz = axis_elem.get('xyz')
            axis = np.array([float(x) for x in axis_xyz.split()])
            
            # Normalize the axis
            axis_norm = np.linalg.norm(axis)
            if axis_norm < 1e-5:
                child_correction = parent_correction
                queue.append((child_link, joint_name, child_correction))
                continue
            
            axis = axis / axis_norm
            
            # If axis is already [0,0,1], no transformation needed
            if np.allclose(axis, [0, 0, 1], atol=1e-5):
                child_correction = parent_correction
                queue.append((child_link, joint_name, child_correction))
                continue
            
            # Calculate rotation to align axis with z-axis [0,0,1]
            z_axis = np.array([0, 0, 1])
            
            # Find rotation axis using cross product
            rot_axis = np.cross(axis, z_axis)
            rot_axis_norm = np.linalg.norm(rot_axis)
            
            # Handle special cases
            if rot_axis_norm < 1e-5:
                # Vectors are parallel or anti-parallel
                dot_product = np.dot(axis, z_axis)
                if dot_product > 0:  # Already aligned
                    child_correction = parent_correction
                    queue.append((child_link, joint_name, child_correction))
                    continue
                else:  # Anti-parallel - rotate 180° around x-axis
                    rotation_matrix = np.array([
                        [1, 0, 0],
                        [0, -1, 0],
                        [0, 0, -1]
                    ])
            else:
                # Normalize rotation axis
                rot_axis = rot_axis / rot_axis_norm
                
                # Calculate angle between vectors
                angle = np.arccos(np.clip(np.dot(axis, z_axis), -1.0, 1.0))
                
                # Create rotation matrix using Rodrigues' formula
                c = np.cos(angle)
                s = np.sin(angle)
                t = 1 - c
                x, y, z = rot_axis
                
                rotation_matrix = np.array([
                    [t*x*x + c, t*x*y - z*s, t*x*z + y*s],
                    [t*x*y + z*s, t*y*y + c, t*y*z - x*s],
                    [t*x*z - y*s, t*y*z + x*s, t*z*z + c]
                ])
            
            # Get or create the joint origin
            origin_elem = joint.find('origin')
            last_elem = origin_elem
            if origin_elem is None:
                origin_elem = ET.SubElement(joint, 'origin')
                origin_elem.set('rpy', '0 0 0')
                origin_elem.set('xyz', '0 0 0')
            
            # Parse existing orientation and position
            rpy_str = origin_elem.get('rpy', '0 0 0')
            xyz_str = origin_elem.get('xyz', '0 0 0')
            
            rpy = np.array([float(x) for x in rpy_str.split()])
            xyz = np.array([float(x) for x in xyz_str.split()])
            
            # Create rotation matrix from current rpy (roll, pitch, yaw)
            original_rot_mat = euler_to_rotation_matrix(rpy[0], rpy[1], rpy[2])
            
            # Create homogeneous transform for joint origin
            joint_origin_transform = np.eye(4)
            joint_origin_transform[:3, :3] = original_rot_mat
            joint_origin_transform[:3, 3] = xyz
            
            # Create correction transform
            correction_transform = np.eye(4)
            correction_transform[:3, :3] = rotation_matrix
            
            # Apply correction to joint origin
            new_joint_transform = np.dot(joint_origin_transform, correction_transform)
            
            # Extract new rotation and translation
            new_rot_mat = new_joint_transform[:3, :3]
            new_xyz = new_joint_transform[:3, 3]
            
            # Convert rotation matrix to Euler angles
            new_rpy = rotation_matrix_to_euler(new_rot_mat)
            
            # Update joint origin
            origin_elem.set('rpy', f"{new_rpy[0]} {new_rpy[1]} {new_rpy[2]}")
            origin_elem.set('xyz', f"{new_xyz[0]} {new_xyz[1]} {new_xyz[2]}")
            
            # Update joint axis to z-axis
            axis_elem.set('xyz', '0 0 1')
            
            # Compute inverse correction for child link
            inv_correction_transform = np.eye(4)
            inv_correction_transform[:3, :3] = rotation_matrix.T  # Transpose = inverse for rotation matrices
            
            # Compute correction for child link
            child_correction = np.dot(parent_correction, inv_correction_transform)
            
            # Add child link to queue
            queue.append((child_link, joint_name, child_correction))
            
            # Update visual and collision elements of the child link
            child_link_elem = link_map.get(child_link)
            if child_link_elem is not None:
                for element_type in ['visual', 'collision']:
                    for element in child_link_elem.findall(f'./{element_type}'):
                        element_origin = element.find('origin')
                        if element_origin is None:
                            continue
                        
                        # Parse element's orientation and position
                        element_rpy_str = element_origin.get('rpy', '0 0 0')
                        element_xyz_str = element_origin.get('xyz', '0 0 0')
                        
                        element_rpy = np.array([float(x) for x in element_rpy_str.split()])
                        element_xyz = np.array([float(x) for x in element_xyz_str.split()])
                        
                        # Create rotation matrix from element rpy
                        element_rot_mat = euler_to_rotation_matrix(element_rpy[0], element_rpy[1], element_rpy[2])
                        
                        # Create homogeneous transform for element origin
                        element_transform = np.eye(4)
                        element_transform[:3, :3] = element_rot_mat
                        element_transform[:3, 3] = element_xyz
                        
                        # Apply correction to element transform
                        new_element_transform = np.dot(element_transform, correction_transform)
                        
                        # Extract new rotation and translation
                        new_element_rot_mat = new_element_transform[:3, :3]
                        new_element_xyz = new_element_transform[:3, 3]
                        
                        # Convert rotation matrix to Euler angles
                        new_element_rpy = rotation_matrix_to_euler(new_element_rot_mat)
                        
                        # Update element origin
                        element_origin.set('rpy', f"{new_element_rpy[0]} {new_element_rpy[1]} {new_element_rpy[2]}")
                        element_origin.set('xyz', f"{new_element_xyz[0]} {new_element_xyz[1]} {new_element_xyz[2]}")
    
    # Write the transformed URDF if output_file is specified
    if output_file:
        tree.write(output_file, encoding='utf-8', xml_declaration=True)
    
    return root

def euler_to_rotation_matrix(roll, pitch, yaw):
    """
    Convert Euler angles to rotation matrix.
    Using 'sxyz' convention (static frame, x-y-z order).
    
    Args:
        roll (float): Rotation around x-axis
        pitch (float): Rotation around y-axis
        yaw (float): Rotation around z-axis
        
    Returns:
        np.ndarray: 3x3 rotation matrix
    """
    # Roll (around x)
    cr, sr = np.cos(roll), np.sin(roll)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    
    # Pitch (around y)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    
    # Yaw (around z)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    
    # Combined rotation: first roll, then pitch, then yaw
    return np.dot(rz, np.dot(ry, rx))

def rotation_matrix_to_euler(R):
    """
    Convert rotation matrix to Euler angles.
    Using 'sxyz' convention (static frame, x-y-z order).
    
    Args:
        R (np.ndarray): 3x3 rotation matrix
        
    Returns:
        tuple: (roll, pitch, yaw) Euler angles
    """
    # Handle singularity (gimbal lock) when pitch is ±90°
    if abs(R[2, 0]) >= 1 - 1e-6:
        # Gimbal lock case
        yaw = 0
        if R[2, 0] < 0:  # pitch = -90°
            pitch = -np.pi/2
            roll = np.arctan2(-R[0, 1], -R[0, 2])
        else:  # pitch = 90°
            pitch = np.pi/2
            roll = np.arctan2(R[0, 1], R[0, 2])
    else:
        # Regular case
        pitch = -np.arcsin(R[2, 0])
        roll = np.arctan2(R[2, 1] / np.cos(pitch), R[2, 2] / np.cos(pitch))
        yaw = np.arctan2(R[1, 0] / np.cos(pitch), R[0, 0] / np.cos(pitch))
    
    return roll, pitch, yaw

def normalize_urdf(input_path, output_path):
    """
    Convenience function to normalize a URDF file.
    
    Args:
        input_path (str): Path to the input URDF file
        output_path (str): Path to save the normalized URDF file
        
    Returns:
        None
    """
    normalize_joint_axes(input_path, output_path)
    print(f"Normalized URDF saved to {output_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python urdf_normalizer.py input.urdf output.urdf")
    else:
        normalize_urdf(sys.argv[1], sys.argv[2])