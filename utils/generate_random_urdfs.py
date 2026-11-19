import argparse
import json
import multiprocessing
import os

if __package__:
    from .single_urdf_generator import SingleUrdfGenerator
else:
    from single_urdf_generator import SingleUrdfGenerator

EMBODIGEN_PATH = os.getcwd()

random_joints_cache = [f"joint_{i}" for i in range(8)]

def generate_single_urdf(i, min_joints, max_joints, total_num=None, project_name=None, only_urdf=False):
    print(f'Generating {i} / {total_num}', end='\r')

    if not only_urdf:
        generate_curobo_config = True   # Whether to generate curobo config file
        generate_robotwin_config = True # Whether to generate robotwin config file
        need_gripper = True             # Whether to include a gripper
    else:
        generate_curobo_config = False   # Whether to generate curobo config file
        generate_robotwin_config = True # Whether to generate robotwin config file
        need_gripper = True             # Whether to include a gripper

    generator = SingleUrdfGenerator()
    result = generator.generate(
        min_joints=min_joints,
        max_joints=max_joints,
        curobo_config=generate_curobo_config,
        robotwin_config=generate_robotwin_config,
        need_gripper=need_gripper
    )
    
    robo_dir = f'./embodiments/{project_name}/robo{i}'
    os.makedirs(robo_dir, exist_ok=True)

    if generate_curobo_config:

        curobo_config_path = os.path.join(robo_dir, 'curobo.yml')
        curobo_raw_config_path = os.path.join(robo_dir, 'curobo_raw.yml')
        collision_config_path = os.path.join(robo_dir, 'collision_random.yml')

        collision_config_str = result['collision_spheres_config']
        curobo_config_str = result['curobo_config']

        # Update curobo config paths
        curobo_config_str = curobo_config_str.replace(
            ' collision_spheres: null',
            f' collision_spheres: {EMBODIGEN_PATH}/embodiments/{project_name}/robo{i}/collision_random.yml'
        )
        curobo_config_str_final = curobo_config_str.replace(
            'urdf_path: null',
            f'urdf_path: {EMBODIGEN_PATH}/embodiments/{project_name}/robo{i}/single_arm.urdf'
        )
        curobo_config_str_raw = curobo_config_str.replace(
            'urdf_path: null',
            f'urdf_path: {EMBODIGEN_PATH}/embodiments/{project_name}/robo{i}/single_arm_raw.urdf'
        )

        # Write curobo config
        with open(curobo_config_path, 'w') as f:
            f.write(curobo_config_str_final)
        # Write curobo config
        with open(curobo_raw_config_path, 'w') as f:
            f.write(curobo_config_str_raw)
        # Write collision config
        with open(collision_config_path, 'w') as f:
            f.write(collision_config_str)

    # Write robotwin config if needed
    if generate_robotwin_config:
        robotwin_config_str = result['robotwin_config']
        robotwin_config_path = os.path.join(robo_dir, 'config.yml')
        with open(robotwin_config_path, 'w') as f:
            f.write(robotwin_config_str)

    urdf_output_path = os.path.join(robo_dir, 'single_arm_raw.urdf')
    xml_str, joints = result['urdf'], result['joints']
    # Write URDF
    with open(urdf_output_path, 'w') as f:
        f.write(xml_str)

    return {
        f"robo{i}": {
            "urdf_path": f'{EMBODIGEN_PATH}/embodiments/{project_name}/robo{i}/single_arm.urdf',
            "dof": len(joints),
            "joints": joints
        }
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_num', '-d', type=int, default=100, help='Number of URDFs to generate (default: 100)')
    parser.add_argument('--min_joints', '-m', type=int, default=6, help='Minimum number of joints (default: 6)')
    parser.add_argument('--max_joints', '-M', type=int, default=7, help='Maximum number of joints (default: 7)')
    parser.add_argument('--processes', '-p', type=int, default=None, 
                        help='Number of parallel processes (default: use all available CPUs; if None, run sequentially)')
    parser.add_argument('--project_name', type=str, default=None)
    parser.add_argument('--only_urdf', action='store_true', help='Only output URDFs')
                        
    args = parser.parse_args()

    project_name = args.project_name
    output_json_path = f'./embodiments/{project_name}/random_urdf_config.json'
    urdf_config_dict = {}

    os.makedirs(f'./embodiments/{project_name}', exist_ok=True)

    with multiprocessing.Pool(processes=args.processes) as pool:
        results = pool.starmap(
            generate_single_urdf,
            [(i, args.min_joints, args.max_joints, args.data_num, project_name, args.only_urdf) for i in range(args.data_num)]
        )

    # Merge results
    for res in results:
        urdf_config_dict.update(res)

    # Save final config to JSON
    with open(output_json_path, "w") as json_file:
        json.dump(urdf_config_dict, json_file, indent=4)
