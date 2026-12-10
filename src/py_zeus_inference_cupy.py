#
# SPDX-License-Identifier: EUPL-1.2
#

import sys
import builtins
import time

from zeus.monitor import ZeusMonitor
from datetime import datetime
from gpufuncs import create_gpu_load, store_results_zeus, UtilSampler

#####

print("Evaluation of ZEUS")

print("Inference example, cupy")

#####
# check for commandline args
factorsize = 1000  # matrix multiplication factor size
duration = 10  # duration of test load [sec]
testid = 0  # slurm job id
for arg in sys.argv[1:]:
    if arg.startswith("--factor="):
        factorsize = int(arg.split("=")[1])
    elif arg.startswith("--duration="):
        duration = int(arg.split("=")[1])
    elif arg.startswith("--testid="):
        testid = int(arg.split("=")[1])

#####
# specify parameters
test_param = dict(
    used_meas_tool="ZEUS",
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

#####
# deactivate print during measurement
def print(*args, **kwargs):
    pass


#####
test_param["proj_name"] = (
    f'{test_param["used_meas_tool"]}_{test_param["used_server"]}_{test_param["used_lifecycle"]}'
)
print("Project:", test_param["proj_name"])

# start energy monitoring
# monitor only for GPU[0]; synchronise with CuPy (default would be PyTorch, which is not needed here)
energy_monitor = ZeusMonitor(gpu_indices=[0], sync_execution_with="cupy")
energy_monitor.begin_window(test_param["proj_name"])
# ZEUS measures energy only: sample GPU/CPU utilisation during the window
util_sampler = UtilSampler()
util_sampler.start()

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
util = util_sampler.stop()
result = energy_monitor.end_window(test_param["proj_name"])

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

# ZEUS specific results
print("ZEUS monitor result:", result)

####
# store results
store_results_zeus(test_param, result, util)

####
