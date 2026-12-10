#
# SPDX-License-Identifier: EUPL-1.2
#

import sys
import builtins
import time
import pandas as pd

from codecarbon import EmissionsTracker
from datetime import datetime
from gpufuncs import create_gpu_load, store_results_cc

#####

print("Evaluation of CodeCarbon")

print("Inference example, cupy")

#####
# check for commandline args
factorsize = 1000  # matrix multiplication factor size
duration = 10  # duration of test load [sec]
testid = 0  # slurm job id
for arg in sys.argv[1:]:
    if arg.startswith("--factor="):
        factorsize = int(arg.split("=")[1])
        print("arg factorsize:", factorsize)
    elif arg.startswith("--duration="):
        duration = int(arg.split("=")[1])
        print("arg duration:", duration)
    elif arg.startswith("--testid="):
        testid = int(arg.split("=")[1])
        print("arg testid:", testid)

#####
# specify parameters
test_param = dict(
    used_meas_tool="CodeCarbon",
    used_lifecycle="inference",
    used_server="cupy",
    used_model="None",
    used_country="DEU",
    used_region="DE-BY",
    used_cloud_provider="",
    used_cloud_region="",
    out_dir="results",
    out_path="",
    out_file="",
    proj_name="",
    chatrequ="",
    chatresp="",
    task=f"Matrix: {factorsize}*{factorsize}",
    task_result="",
    numrun=0,
    ttft=0.0,
    tokenrate=0.0,
    testid=f"{testid}",
)

today = datetime.now().strftime("%Y%m%d")
# generic out-file
test_param["out_file"] = f"energymeas_cp_{today}.csv"
test_param["out_path"] = f'{test_param["out_dir"]}/{test_param["out_file"]}'
# CodeCarbon specific out-file
out_file_cc = f"cc_inf_cupy_{today}.csv"
out_path_cc = f'{test_param["out_dir"]}/{out_file_cc}'


#####
# deactivate print during measurement
def print(*args, **kwargs):
    pass


#####
test_param["proj_name"] = (
    f'{test_param["used_meas_tool"]}_{test_param["used_server"]}_{test_param["used_lifecycle"]}'
)
print("Project:", test_param["proj_name"])

# Initialize/start tracker
tracker = EmissionsTracker(
    project_name=test_param["proj_name"],
    output_dir=test_param["out_dir"],
    output_file=out_file_cc,
)
tracker.start()

####
# run inference
print("Run inference")
print(f'Task: {test_param["task"]}')

# run cupy load for duration=x
i = 0
start_time = time.time()
run_time = 0.0
while run_time < duration:
    output = create_gpu_load(factorsize)
    i = i + 1
    run_time = time.time() - start_time

test_param["numrun"] = i

print("Run inference ... done")
####

# stop energy monitoring
tracker.stop()

#####
# reactivate print
print = builtins.print

####
# get results

# Task successful?
test_param["task_result"] = (
    f'Multiplications: {test_param["numrun"]} in {duration}[sec]'
)

print(f'Run: {test_param["numrun"]}, runtime: {run_time:.3f} sec')

# CodeCarbon specific results
uploaded_file = out_path_cc
cc_df = pd.read_csv(uploaded_file)
print("Results imported from csv file: ", uploaded_file)

####
# store results
store_results_cc(test_param, cc_df)

####
