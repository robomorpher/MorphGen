#!/usr/bin/env python3
import os
import sys
import glob
import re
import subprocess
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Set color output
GREEN = '\033[0;32m'
YELLOW = '\033[0;33m'
BLUE = '\033[0;34m'
NC = '\033[0m'  # No Color

def print_colored(color, message):
    print(f"{color}{message}{NC}")

# Get absolute path of current directory
EMBODIGEN_PATH = os.getcwd()
print_colored(BLUE, f"Current path: {EMBODIGEN_PATH}")

# Check if embodiments directory exists
if not os.path.isdir("./embodiments/random_urdf"):
    print_colored(YELLOW, "Warning: ./embodiments/random_urdf directory not found")
    
    # Check if in parent directory
    if os.path.isdir("../embodiments/random_urdf"):
        print("Found Embodiments/Random_URDF in parent directory, switching...")
        os.chdir("..")
        EMBODIGEN_PATH = os.getcwd()
        print_colored(BLUE, f"Updated path: {EMBODIGEN_PATH}")
    else:
        print_colored(YELLOW, "Please ensure you're running this script in the correct directory")
        print("Script should be run in the repository root directory containing Embodiments/Random_URDF")
        
        # Ask user if they want to specify a path
        answer = input("Do you want to manually specify the absolute path to the Embodiments directory? (y/n): ")
        if answer.lower() == "y":
            EMBODIGEN_PATH = input("Please enter the absolute path: ")
            if not os.path.isdir(f"{EMBODIGEN_PATH}/Embodiments/Random_URDF"):
                print_colored(YELLOW, f"Error: Cannot find Embodiments/Random_URDF directory at the specified path")
                sys.exit(1)
            os.chdir(EMBODIGEN_PATH)
            print_colored(BLUE, f"Switched to: {EMBODIGEN_PATH}")
        else:
            sys.exit(1)

# Export environment variable
os.environ["EMBODIGEN_PATH"] = EMBODIGEN_PATH
print_colored(BLUE, f"Setting environment variable: EMBODIGEN_PATH={EMBODIGEN_PATH}")

# Counters for statistics
count_total = 0
count_updated = 0
count_error = 0
stats_lock = threading.Lock()

# Process a single template file
def process_template_file(tmp_file):
    global count_total, count_updated, count_error
    
    # Get target filename (remove _tmp suffix)
    target_file = tmp_file.replace("_tmp.yml", ".yml")
    dir_name = os.path.dirname(tmp_file)
    base_name = os.path.basename(target_file)
    
    with stats_lock:
        count_total += 1
        current_count = count_total
    
    print(f"Processing [{current_count}]: {YELLOW}{tmp_file}{NC} -> {GREEN}{target_file}{NC}")
    
    # Use envsubst to replace environment variables
    try:
        with open(tmp_file, 'r') as f:
            content = f.read()
        
        # Replace ${EMBODIGEN_PATH} with the actual path
        new_content = content.replace("${EMBODIGEN_PATH}", EMBODIGEN_PATH)
        
        with open(target_file, 'w') as f:
            f.write(new_content)
        
        print(f"  {GREEN}✓{NC} Successfully replaced ${{EMBODIGEN_PATH}} -> {EMBODIGEN_PATH}")
        
        with stats_lock:
            count_updated += 1
        
        # Check if placeholders were actually replaced
        if "${EMBODIGEN_PATH}" in content:
            if EMBODIGEN_PATH in new_content:
                print(f"  {GREEN}✓{NC} Confirmed path was correctly replaced")
            else:
                print(f"  {YELLOW}!{NC} Warning: Could not confirm if path was correctly replaced")
    except Exception as e:
        print(f"  {YELLOW}✗{NC} Replacement failed: {str(e)}")
        with stats_lock:
            count_error += 1

# Get all robo directories
print_colored(BLUE, "Searching for robo directories...")
robo_dirs = glob.glob("./embodiments/random_urdf/robo*", recursive=True)

if not robo_dirs:
    print_colored(YELLOW, "No robo directories found")
    sys.exit(1)

print_colored(GREEN, f"Found {len(robo_dirs)} robo directories")

# Process each robo directory
print_colored(BLUE, "Starting to process configuration files in all robo directories...")

# Collect all template files
all_template_files = []
for robo_dir in robo_dirs:
    print_colored(BLUE, f"Processing directory: {robo_dir}")
    
    # Find all template files in this directory
    config_files = glob.glob(f"{robo_dir}/*_tmp.yml")
    
    if not config_files:
        print_colored(YELLOW, f"No *_tmp.yml files found in {robo_dir}")
        continue
    
    all_template_files.extend(config_files)

# Process files in parallel using ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
    executor.map(process_template_file, all_template_files)

# Results summary
print(f"\n{BLUE}Processing complete!{NC}")
print(f"Total processed: {count_total} files")
print(f"Successfully updated: {GREEN}{count_updated}{NC} files")
if count_error > 0:
    print(f"Failed to process: {YELLOW}{count_error}{NC} files")

# Final instructions
print(f"\n{GREEN}All template files have been processed!{NC}")
print("To use in a new environment, run this script again")
