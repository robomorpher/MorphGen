import random
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

import numpy as np
import transforms3d as tf3d
import yaml
from scipy.stats import truncnorm

class SingleUrdfGenerator:
    def __init__(self):
        self.joint_types = ["revolute"] # TODO: "continuous", "fixed", "prismatic"
        self.counter = 0
        self.collision_list = {}
        self.last_joint_direction = None
        self.last_joint_axis = None
        
    def generate(self, min_joints=3, max_joints=6, need_gripper=False, curobo_config=False, robotwin_config=False):
        # generate baselink
        num_joints = random.randint(min_joints, max_joints)
        robot = ET.Element('robot', name="RandomSingleUrdf")
        base_link = ET.Element('link', name="base_link")
        robot.append(base_link)
        last_joint_xyz = None
        joint_types = []
        self.last_joint_direction = None
        self.last_joint_axis = None
        self.counter = 0    
        
        parent = "base_link"
        W_rot_J = np.eye(3)

        total_len = self._get_random_total_link_length()
        link_len_list = []
        for i in range(num_joints):
            link_len_list.append(self._get_random_link_length(i))
        gen_sum = sum(link_len_list)
        link_len_list = [x * total_len / gen_sum for x in link_len_list]

        for i in range(num_joints):
            
            child_link = f"link_{i}"
            robot.append(ET.Element('link', name=child_link))
            joint_types.append("orthometric")
            joint, W_rot_J = self._generate_joint_orthometric(parent, child_link,\
                                                              link_id=i, \
                                                              W_rot_J=W_rot_J, \
                                                              is_last_joint=(i == num_joints - 1), \
                                                              link_len=link_len_list[i]
                                                              )
            robot.append(joint)
            parent = child_link
            if i == num_joints - 1:
                last_joint_xyz = joint.find('origin').attrib['xyz']
                last_link_name = child_link
            
        # transform to xml string
        xml_str = minidom.parseString(ET.tostring(robot)).toprettyxml()
        
        # add visual meshes
        xml_str_with_visuals = self._add_visual_mesh(xml_str)
        
        # add gripper
        gripper = None
        if need_gripper:
            grippers = ['aloha']
            gripper = grippers[0]
            gripper_template_path = Path(f'./embodiments/templates/{gripper}_gripper/gripper.urdf.template')
            if gripper_template_path.exists():
                with open(gripper_template_path, 'r') as f:
                    gripper_template = f.read()
                if last_joint_xyz is not None:
                    search_str = '<origin xyz="_ _ _" rpy="_ _ _" />' # locate the placeholder
                    search_str2 = '<parent link="_last_link_" />'
                    replace_str = f'<origin xyz="0.0 0.0 -0.08" rpy="{0} {1.5707963267948966} {0}" />'
                    replace_str2 = f'<parent link="{last_link_name}" />'
                    if search_str in gripper_template:
                        gripper_template = gripper_template.replace(search_str, replace_str)
                        gripper_template = gripper_template.replace(search_str2, replace_str2)
                    else:
                        print("[Error] Could not find the exact origin tag in gripper template")
                xml_str_with_visuals = xml_str_with_visuals.replace('</robot>', f'{gripper_template}\n</robot>')
        
        res = {}
        res["urdf"] = xml_str_with_visuals
        res['joints'] = [j.attrib['name'] for j in robot.findall('joint')]
        
        if curobo_config:
            gripper_collision_template_path = Path(f'./embodiments/templates/{gripper}_gripper/template.yml')
            curobo_template, collision_spheres_yaml = \
                self._generate_curobo_config_with_gripper(last_link_name, 
                                                          num_joints, 
                                                          gripper_collision_template_path)
            res["curobo_config"] = curobo_template
            res["collision_spheres_config"] = collision_spheres_yaml

        if robotwin_config:
            template_path = Path(f'./embodiments/templates/config_templates/config_dofs{num_joints}_template.yml')
            if num_joints < 2 or num_joints > 8:
                print("[Error] Number of joints out of range for robotwin config")
            else:
                with open(template_path, 'r') as f:
                    robotwin_template = f.read()
            gripper_collision_template_path = Path(f'./embodiments/templates/{gripper}_gripper/template.yml')
            with open(gripper_collision_template_path, 'r') as f:
                gripper_collision_template = yaml.safe_load(f)
                
            robotwin_template =  robotwin_template.replace('gripper_name: null', 
                f'gripper_name: {[gripper_collision_template["gripper_name"][0], gripper_collision_template["gripper_name"][0]]}')
            
            robotwin_template = robotwin_template.replace('gripper_bias: null', 
                f'gripper_bias: {gripper_collision_template["gripper_bias"]}')
            
            robotwin_template = robotwin_template.replace('gripper_scale: null', 
                f'gripper_scale: {gripper_collision_template["gripper_scale"]}')
            
            robotwin_template = robotwin_template.replace('global_trans_matrix: null', 
                f'global_trans_matrix: {[[0, 0, 1], [0, 1, 0], [-1, 0, 0]]}')
            
            res["robotwin_config"] = robotwin_template
        
        return res

    
    def _generate_joint_orthometric(self, parent_link, child_link, link_id, W_rot_J=None, is_last_joint=False, link_len=None):
        joint_type = random.choice(self.joint_types)
        joint = ET.Element('joint', name=f"joint_{self.counter}", type=joint_type)
        
        ET.SubElement(joint, 'parent', link=parent_link)
        ET.SubElement(joint, 'child', link=child_link)
        
        '''
            choose the direction of the joint
        '''
        if link_id == 0:
            W_joint_direct_normalized = np.array([0, 0, 1])
            self.last_joint_direction = W_joint_direct_normalized
        else:
            while True:
                W_joint_direct = self._get_random_joint_direction()
                W_joint_direct_normalized = W_joint_direct / np.linalg.norm(W_joint_direct)
                last_joint_direction_normalized = self.last_joint_direction / np.linalg.norm(self.last_joint_direction)
                # judge if inverse direction
                dot_product = np.dot(W_joint_direct_normalized, last_joint_direction_normalized)
                angle = np.arccos(dot_product)
                if not (np.isclose(angle, np.pi, atol=np.radians(5)) or np.isnan(angle)):
                    break
                
        '''
            choose the length of the link
        '''
        if link_len is None:
            length = self._get_random_link_length(link_id)
        else:
            length = link_len
        
        # transform to joint frame
        W_joint_xyz = W_joint_direct_normalized * length
        self.last_joint_direction = W_joint_direct_normalized
        J_joint_xyz = W_rot_J.T.dot(W_joint_xyz)  
        
        '''
            choose the rpy of the joint
        '''
        if link_id == 0:
            joint_rpy = [0, 0, 0]
        elif is_last_joint:
            while True:
                r_choices = [0.0, np.pi/2, -np.pi/2, np.pi]
                p_choices = [0.0, np.pi/2, -np.pi/2, np.pi]
                joint_rpy = [random.choice(r_choices), random.choice(p_choices), 0.0]
                tmp_updated_rot = W_rot_J @ tf3d.euler.euler2mat(joint_rpy[0], joint_rpy[1], joint_rpy[2])
                # the last joint must be upward
                if tmp_updated_rot[2, 2] <= 0:
                    break
        else:
            # r and p have a probability to be 0, ±90, or 180 degrees, y must be 0
            # 75% orthometric, 25% parallel
            r_choices = [0.0, np.pi/2, -np.pi/2, np.pi]
            p_choices = [0.0, np.pi/2, -np.pi/2, np.pi]
            joint_rpy = [random.choice(r_choices), random.choice(p_choices), 0.0]
            
            # add perturbation
            if random.random() < 0.05:
                r_perturbation = np.random.normal(0, 0.09)
                joint_rpy[0] += r_perturbation
            if random.random() < 0.05:
                p_perturbation = np.random.normal(0, 0.09)
                joint_rpy[1] += p_perturbation

        W_rot_J = W_rot_J @ tf3d.euler.euler2mat(joint_rpy[0], joint_rpy[1], joint_rpy[2])
        
        '''
            generate xml
        '''
        ET.SubElement(joint, 'origin', xyz=' '.join(map(str, J_joint_xyz)), 
                               rpy=' '.join(map(str, joint_rpy)))
        
        # rotation axis
        axis = (0, 0, 1)
        ET.SubElement(joint, 'axis', xyz=' '.join(map("{:.3f}".format, axis)))
        
        # limit
        if joint_type == "revolute":
            lower = -np.pi*2
            upper = np.pi*2
            effort = 100 
            velocity = 5.0
            ET.SubElement(joint, 'limit', lower=f"{lower:.3f}", upper=f"{upper:.3f}",
                        effort=f"{effort:.3f}", velocity=f"{velocity:.3f}")
        
        self.counter += 1
        return joint, W_rot_J
    
    def _get_random_total_link_length(self):
        val = random.random()
        if val < 0.95:
            a, b = 0.8, 1.6
        elif val < 0.98:
            a, b = 1.6, 2.0
        else:
            a, b = 0.3, 0.8
        return random.random() * (b - a) + a

    def _get_random_link_length(self, link_id):

        if link_id == 0:
            mu, sigma = 0.1576, 0.1071
        elif link_id == 1:
            mu, sigma = 0.1035, 0.0805
        elif link_id == 2:
            mu, sigma = 0.3029, 0.1715
        elif link_id == 3:
            mu, sigma = 0.2270, 0.1282
        elif link_id == 4:
            mu, sigma = 0.1532, 0.1862
        elif link_id == 5:
            mu, sigma = 0.1112, 0.0677
        elif link_id == 6:
            mu, sigma = 0.1103, 0.0222
        else:
            mu, sigma = 0.1665285714, 0.1090571429
        
        max_val = 0.35 if random.random() > 0.95 else 0.65
        max_val = max(max_val, mu + 0.1)
        a = (0.0 - mu) / sigma
        b = (max_val - mu) / sigma

        rvs = truncnorm.rvs(a, b, loc=mu, scale=sigma, size=1)
        return float(rvs[0])

    def _get_random_joint_direction(self):
        joint_direct = [0.0, 0.0, 0.0]
        prob = random.random()
        if prob <= 0.6:  # 60% chance for one non-zero element
            # For single axis: 15% x, 15% y, 70% z
            axis_prob = random.random()
            if axis_prob < 0.15:  # 15% chance for x
                joint_direct[0] = np.random.uniform(0.0, 1.0)
            elif axis_prob < 0.3:  # 15% chance for y
                joint_direct[1] = np.random.uniform(0.0, 1.0)
            else:  # 70% chance for z
                joint_direct[2] = np.random.uniform(0.0, 1.0)
        elif prob < 0.99:  # 39% chance for two non-zero elements
            # For dual axes: 90% includes z, then 50-50 for x and y
            if random.random() < 0.9:  # 90% chance to include z
                joint_direct[2] = np.random.uniform(0.0, 1.0)
                # 50-50 for x or y as the second axis
                if random.random() < 0.5:
                    joint_direct[0] = np.random.uniform(0.0, 1.0)
                else:
                    joint_direct[1] = np.random.uniform(0.0, 1.0)
            else:  # 10% chance for x and y only
                joint_direct[0] = np.random.uniform(0.0, 1.0)
                joint_direct[1] = np.random.uniform(0.0, 1.0)
        else:  # 0.01% chance for three non-zero elements
            joint_direct[0] = np.random.uniform(0.0, 1.0)
            joint_direct[1] = np.random.uniform(0.0, 1.0)
            joint_direct[2] = np.random.uniform(0.0, 1.0)
        return joint_direct
    
    def _generate_collision_spheres(self, start_point, end_point):
        ## add collision for curobo
        start_point = np.array(start_point)
        end_point = np.array(end_point)
        
        # Calculate direction vector
        direction = end_point - start_point
        length = np.linalg.norm(direction)
        
        # Check if length is too small
        if length < 0.01:
            # If length is extremely small, just place one tiny sphere at origin
            result = [{
                "center": np.array([0.0, 0.0, 0.0]),
                "radius": 0.001
            }]
            return result
            
        # Truncate 0.04 from both ends
        unit_direction = direction / length
        start_point = start_point + 0.0 * unit_direction
        end_point = end_point - 0.0 * unit_direction
        # Recalculate length after truncation
        length = np.linalg.norm(end_point - start_point)
        
        sphere_radius = 0.035
        sphere_spacing = 0.02
        result = []
        
        if length <= 0.07:
            # If length is small, just place one sphere in the middle
            sphere_positions = [0.5]  # Position at 50% of the vector
        else:
            # Place spheres with the edge ones tangent to endpoints
            # First and last spheres should be at distance = sphere_radius from endpoints
            first_pos = sphere_radius / length 
            last_pos = 1.0 - (sphere_radius / length)
            
            # Calculate how many spheres we can fit in between
            available_length = length - 2 * sphere_radius
            num_middle_spheres = max(0, int(available_length / sphere_spacing))
            
            if num_middle_spheres == 0:
                sphere_positions = [first_pos, last_pos]
            else:
                middle_interval = (last_pos - first_pos) / (num_middle_spheres + 1)
                sphere_positions = [first_pos + i * middle_interval for i in range(num_middle_spheres + 2)]
        
        for pos in sphere_positions:
            sphere_center = start_point + pos * (end_point - start_point)
            result.append({
                "center": sphere_center,
                "radius": sphere_radius
            })
        return result
        ## end of add collision for curobo

    def _add_visual_mesh(self, urdf_xml):
        """
            Add visual meshes to a URDF:
            - Spheres for joints (radius 0.05)
            - Cylinders for links (radius 0.03)
            - Box for base_link
            Args:
                urdf_xml (str): URDF XML string
            Returns:
                str: Modified URDF XML string with visual meshes
        """
        # Parse the URDF XML to create an ElementTree structure
        root = ET.fromstring(urdf_xml)

        # Create dictionaries to map joint names to their elements and links
        joints = {joint.attrib['name']: joint for joint in root.findall('joint')}
        links = {link.attrib['name']: link for link in root.findall('link')}
        num_joints = len(joints)
        
        # Create a mapping of joints and their connection data
        joint_data = {}
        for joint_name, joint in joints.items():
            parent = joint.find('parent').attrib['link']
            child = joint.find('child').attrib['link']
            origin = joint.find('origin')
            
            # Store joint information (parent -> child with joint properties)
            joint_data[joint_name] = {
                'parent': parent,
                'child': child,
                'xyz': [float(x) for x in origin.attrib['xyz'].split()],
                'rpy': [float(r) for r in origin.attrib['rpy'].split()]
            }
        
        # Create a mapping of child link to its parent joint for easy reference
        child_to_joint = {}
        for joint_name, data in joint_data.items():
            child_to_joint[data['child']] = joint_name

        base_link = links['base_link']
        
        for joint_name, data in joint_data.items():
            parent_link = links[data['parent']]
            
            # Replace the joint sphere creation with a cylinder
            visual_joint = ET.SubElement(parent_link, 'visual')
            
            # Get the joint axis (default is [0,0,1] if not specified)
            joint_axis = [0, 0, 1]  # default
            axis_elem = joints[joint_name].find('axis')
            if axis_elem is not None:
                joint_axis = [float(x) for x in axis_elem.attrib['xyz'].split()]
            
            # Calculate rotation to align cylinder with joint axis
            z_axis = np.array([0, 0, 1])
            axis_vec = np.array(joint_axis)
            axis_vec = axis_vec / np.linalg.norm(axis_vec)
            
            # Calculate rotation from z-axis to joint axis
            dot_product = np.clip(np.dot(z_axis, axis_vec), -1.0, 1.0)
            
            if np.isclose(abs(dot_product), 1.0, atol=1e-6):
                if dot_product > 0:  # Parallel to z-axis
                    joint_rpy = data['rpy']
                else:  # Anti-parallel to z-axis
                    joint_rpy = [data['rpy'][0] + np.pi, data['rpy'][1], data['rpy'][2]]
            else:
                # Calculate rotation from z-axis to joint axis
                pitch = np.arctan2(np.sqrt(axis_vec[0]**2 + axis_vec[1]**2), axis_vec[2])
                roll = 0
                yaw = np.arctan2(axis_vec[1], axis_vec[0])
                joint_rpy = [roll, pitch, yaw]
            
            # Set joint cylinder origin and orientation
            ET.SubElement(visual_joint, 'origin', 
                          xyz=' '.join(map(str, data['xyz'])), 
                          rpy=' '.join(map(str, joint_rpy)))
            
            # Create cylinder geometry for joint
            geometry_joint = ET.SubElement(visual_joint, 'geometry')
            ET.SubElement(geometry_joint, 'cylinder', 
                          radius="0.04",  # Slightly smaller than original sphere
                          length="0.08")  # Short cylinder to represent joint
            
            # Add material/color
            material_joint = ET.SubElement(visual_joint, 'material', name=f"{joint_name}_color")
            ET.SubElement(material_joint, 'color', rgba="0.0 0.0 0.0 1.0")
            
            # Add link cylinders
            if data['parent'] != 'base_link':
                # Find the parent's joint to get its xyz offset
                parent_joint_name = child_to_joint.get(data['parent'])
                if parent_joint_name:
                    # Get current joint origin xyz
                    current_xyz = np.array(data['xyz'])
                    
                    # Calculate cylinder parameters
                    # The cylinder starts at parent's joint origin (0,0,0 relative to parent)
                    # and extends to the current joint's origin on the parent
                    # NOTE: Current joint origin is already relative to parent
                    start_point = np.array([0, 0, 0])  # Origin in parent's frame
                    end_point = current_xyz
                    
                    # Calculate length and direction
                    cylinder_vector = end_point - start_point
                    cylinder_length = max(np.linalg.norm(cylinder_vector), 1e-4)
                    
                    
                    # Create cylinder visual element for the link
                    visual_link = ET.SubElement(links[data['parent']], 'visual')
                    
                    # Calculate midpoint (origin for cylinder)
                    cylinder_midpoint = start_point + cylinder_vector / 2
                    
                    # Calculate rotation to align cylinder with direction
                    cylinder_dir = cylinder_vector / cylinder_length
                    z_axis = np.array([0, 0, 1])
                    
                    # Determine rotation from z-axis to cylinder direction
                    dot_product = np.clip(np.dot(z_axis, cylinder_dir), -1.0, 1.0)
                    
                    # Handle alignment cases
                    if np.isclose(abs(dot_product), 1.0, atol=1e-6):
                        if dot_product > 0:  # Parallel to z-axis
                            rpy = [0, 0, 0]
                        else:  # Anti-parallel to z-axis
                            rpy = [np.pi, 0, 0]
                    else:
                        # General case: calculate rotation from z-axis to vector
                        pitch = np.arctan2(np.sqrt(cylinder_dir[0]**2 + cylinder_dir[1]**2), cylinder_dir[2])
                        roll = 0
                        yaw = np.arctan2(cylinder_dir[1], cylinder_dir[0])
                        rpy = [roll, pitch, yaw]
                    
                    # Set cylinder origin and orientation
                    ET.SubElement(visual_link, 'origin', 
                                xyz=' '.join(map(str, cylinder_midpoint)), 
                                rpy=' '.join(map(str, rpy)))
                    
                    # Create cylinder geometry
                    geometry_link = ET.SubElement(visual_link, 'geometry')
                    ET.SubElement(geometry_link, 'cylinder', 
                                radius="0.03", 
                                length=str(cylinder_length))
                    
                    # Set colors with varying shades
                    material_link = ET.SubElement(visual_link, 'material', 
                                                name=f"{data['parent']}_cylinder_color")
                    
                    ## add collision spheres
                    collision_spheres = self._generate_collision_spheres(start_point, end_point)
                    self.collision_list[data['parent']] = collision_spheres
                    
                    # Use index from link name for color variation if available
                    try:
                        link_index = int(data['parent'].split('_')[-1])
                        # Increase contrast between links with a wider range of gray values
                        # Start darker (0.15) and use larger step (0.2) for more distinct differences
                        gray_value = min(0.15 + link_index * 0.2, 0.95)
                        # Use pure gray (same value for R, G, B)
                        ET.SubElement(material_link, 'color', 
                                    rgba=f"{gray_value} {gray_value} {gray_value} 1.0")
                    except (ValueError, IndexError):
                        # Default color - pure medium gray
                        ET.SubElement(material_link, 'color', 
                                    rgba="0.5 0.5 0.5 1.0")
                else:
                    raise ValueError(f"Parent joint {parent_joint_name} not found for link {data['parent']}")
            elif data['parent'] == 'base_link':
                # Add cylinder from base_link to first joint
                visual_link = ET.SubElement(base_link, 'visual')
                
                # The cylinder goes from base origin to joint0
                cylinder_vector = np.array(data['xyz'])
                cylinder_length = max(np.linalg.norm(cylinder_vector), 1e-4)
                
                # Midpoint for cylinder origin
                cylinder_midpoint = cylinder_vector / 2
                
                # Calculate rotation
                cylinder_dir = cylinder_vector / cylinder_length
                z_axis = np.array([0, 0, 1])
                
                # Get rotation from z-axis to cylinder direction
                dot_product = np.clip(np.dot(z_axis, cylinder_dir), -1.0, 1.0)
                
                if np.isclose(abs(dot_product), 1.0, atol=1e-6):
                    if dot_product > 0:  # Parallel
                        rpy = [0, 0, 0]
                    else:  # Anti-parallel
                        rpy = [np.pi, 0, 0]
                else:
                    # Calculate rotation
                    pitch = np.arctan2(np.sqrt(cylinder_dir[0]**2 + cylinder_dir[1]**2), cylinder_dir[2])
                    roll = 0
                    yaw = np.arctan2(cylinder_dir[1], cylinder_dir[0])
                    rpy = [roll, pitch, yaw]
                
                # Set cylinder origin
                ET.SubElement(visual_link, 'origin', 
                                xyz=' '.join(map(str, cylinder_midpoint)), 
                                rpy=' '.join(map(str, rpy)))
                
                # Create cylinder
                geometry_link = ET.SubElement(visual_link, 'geometry')
                ET.SubElement(geometry_link, 'cylinder', 
                                radius="0.03", 
                                length=str(cylinder_length))
                
                # Set color
                material_link = ET.SubElement(visual_link, 'material', 
                                            name="base_to_first_link_color")
                ET.SubElement(material_link, 'color', rgba="1.0 1.0 1.0 1.0")
                
                # add collision spheres
                start_point = [0, 0, 0]
                end_point = cylinder_vector
                collision_spheres = self._generate_collision_spheres(start_point, end_point)
                self.collision_list[data['parent']] = collision_spheres
                
        # The final link cylinder
        if data['child'] == f"link_{num_joints-1}":
            visual_link = ET.SubElement(links[data['child']], 'visual')
            end_point = [0, 0, -0.05]
            
            ET.SubElement(visual_link, 'origin',
                         xyz=' '.join(map(str, end_point)),
                         rpy=' '.join(map(str, [0, 3.14159265359, 0])))
            
            geometry_link = ET.SubElement(visual_link, 'geometry')
            ET.SubElement(geometry_link, 'cylinder',
                         radius="0.03",
                         length="0.1") # Final link to end-effector
            
            material_link = ET.SubElement(visual_link, 'material',
                                        name=f"link_{num_joints-1}_cylinder_color")
            ET.SubElement(material_link, 'color',
                         rgba="0.2 0.2 0.2 1.0")
        
            # add collision spheres
            start_point = [0, 0, 0]
            collision_spheres = self._generate_collision_spheres(start_point, end_point)
            self.collision_list[data['child']] = collision_spheres
        
        # Convert back to XML string
        return minidom.parseString(ET.tostring(root)).toprettyxml()

    def _generate_curobo_config_with_gripper(self, last_link_name, num_joints, gripper_path):
        link_nums = int(last_link_name[-1])+1
        curobo_template_path = Path('./embodiments/templates/config_templates/curobo_template.yml')
        with open(curobo_template_path, 'r') as f:
            curobo_template = f.read()
        
        with open(gripper_path, 'r') as file:
            gripper_collision_template = yaml.safe_load(file)
            
        curobo_template = curobo_template.replace('ee_link: null', f'ee_link: "{last_link_name}"')
        
        # collision_link_names
        collision_links = ["base_link"] + [f"link_{i}" for i in range(link_nums)] + \
            gripper_collision_template["collision_link_names"]
            
        curobo_template = curobo_template.replace('collision_link_names: []',\
                                                  f'collision_link_names: {collision_links}')
        
        # self_collision_ignore 
        self_collision_ignore = {}
        self_collision_ignore["base_link"] = ["link_0"]
        for i in range(link_nums):
            neighbors = []
            if i > 0:
                neighbors.append(f"link_{i-1}")
            else:
                neighbors.append("base_link")
            if i < link_nums-1:
                neighbors.append(f"link_{i+1}")
            self_collision_ignore[f"link_{i}"] = neighbors
        last_link = f"link_{link_nums-1}"
        
        # Add collision_ignore from gripper template
        gripper_collision_ignore = gripper_collision_template["collision_ignore"]
        for link_name, ignore_links in gripper_collision_ignore.items():
            self_collision_ignore[link_name] = ignore_links
            
            # Add the last arm link to the gripper parts' ignore list
            if link_name not in self_collision_ignore[last_link]:
                self_collision_ignore[last_link].append(link_name)
            
            # Add the gripper part to the last arm link's ignore list
            if last_link not in self_collision_ignore[link_name]:
                self_collision_ignore[link_name].append(last_link)
        curobo_template = curobo_template.replace('self_collision_ignore: {}',\
                                                  f'self_collision_ignore: {self_collision_ignore}')
        
        # self_collision_buffer
        self_collision_buffer = {}
        for i in range(link_nums):
            self_collision_buffer[f"link_{i}"] = 0.0
        for link_name in gripper_collision_template["collision_link_names"]:
            self_collision_buffer[link_name] = 0.0
        curobo_template = curobo_template.replace('self_collision_buffer: {}', \
                                                f'self_collision_buffer: {self_collision_buffer}')
        
        # mesh_link_names
        mesh_links = ["base_link"] + [f"link_{i}" for i in range(link_nums)] + \
                gripper_collision_template["collision_link_names"]
        curobo_template = curobo_template.replace('mesh_link_names: []', \
                                                f'mesh_link_names: {mesh_links}')
        
        # lock_joint_names
        lock_joints = {}
        for joint_name in gripper_collision_template["lock_joint_names"]:
            lock_joints[joint_name] = 0.0
        curobo_template = curobo_template.replace('lock_joints: {}', f'lock_joints: {lock_joints}')
        
        # joint_names
        joint_names = [f"joint_{i}" for i in range(num_joints)]
        curobo_template = curobo_template.replace('joint_names: []', f'joint_names: {joint_names}')
        
        # retract_config
        retract_config = [0] * num_joints
        curobo_template = curobo_template.replace('retract_config: []', f'retract_config: {retract_config}')
        
        # null_space_weight
        null_space_weight = [1] * num_joints
        curobo_template = curobo_template.replace('null_space_weight: []', f'null_space_weight: {null_space_weight}')
        
        # cspace_distance_weight
        cspace_distance_weight = [1] * num_joints
        curobo_template = curobo_template.replace('cspace_distance_weight: []',\
                                                  f'cspace_distance_weight: {cspace_distance_weight}')
        
        # Build collision spheres dictionary in YAML format
        collision_spheres_yaml = "collision_spheres:\n"
        for link_name, spheres in self.collision_list.items():
            collision_spheres_yaml += f"  {link_name}:\n"
            for sphere in spheres:
                center = sphere["center"]
                radius = sphere["radius"]
                collision_spheres_yaml += f"    - \"center\": [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]\n"
                collision_spheres_yaml += f"      \"radius\": {radius:.5f}\n"
        
        # Add gripper collision spheres from template
        for link_name, spheres in gripper_collision_template["collision_spheres"].items():
            collision_spheres_yaml += f"  {link_name}:\n"
            for sphere in spheres:
                center = sphere["center"]
                radius = sphere["radius"]
                collision_spheres_yaml += f"    - \"center\": [{center[0]}, {center[1]}, {center[2]}]\n"
                collision_spheres_yaml += f"      \"radius\": {radius}\n"
        
        return curobo_template, collision_spheres_yaml
