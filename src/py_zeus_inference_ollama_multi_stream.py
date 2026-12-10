#
# SPDX-License-Identifier: EUPL-1.2
#

import os
import sys
import builtins
import time
import random

from statistics import mean
from zeus.monitor import ZeusMonitor
from ollama import chat
from ollama import ChatResponse
from datetime import datetime
from gpufuncs import store_results_zeus, UtilSampler
from datasets import load_dataset
from concurrent.futures import ThreadPoolExecutor

#####

print("Evaluation of Zeus")

print("Inference example, ollama")
print("Multiple parallel threads for requests")
print("Ollama response as stream (to measure TTFT)")
print("Use random prompts from Ultrachat")

#####
# configure prompts
PROMPT_TYPE = (
    "random"  # fixed (predefined,identical) or random (from ultrachat,various)
)
PROMPT_FIXED = "Why is the sky blue?"  # fixed prompt
MAX_PROMPTS = 32  # number of (parallel) prompts
MAX_LEN = 200  # max. length of prompt

#####
# check for commandline args
arg_model = None
testid = 10000
for arg in sys.argv[1:]:
    if arg.startswith("--model="):
        arg_model = arg.split("=")[1]
        print("arg model:", arg_model)
    elif arg.startswith("--testid="):
        testid = int(arg.split("=")[1])
        print("arg testid:", testid)

#####
# specify parameters
test_param = dict(
    used_meas_tool="Zeus",
    used_lifecycle="inference",
    used_server="ollama",
    used_model="llama3",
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
    task="Chat",
    task_result="",
    ttft=0.0,
    tokenrate=0.0,
    numrun=0,
    testid=f"{testid}",
)
if arg_model == "llama3" or arg_model == "nemotron-3-nano":
    test_param["used_model"] = arg_model  # overwrite default model
else:
    print(f"Specified model ({arg_model}) not available, default used.")

today = datetime.now().strftime("%Y%m%d")
# generic out-file
test_param["out_file"] = f"energymeas_oll_{today}.csv"
test_param["out_path"] = f'{test_param["out_dir"]}/{test_param["out_file"]}'

print(f'Specified model: {test_param["used_model"]}')
print(f'Specified region: {test_param["used_country"]}, {test_param["used_region"]}')
print(
    f'Specified cloud: {test_param["used_cloud_provider"]}, {test_param["used_cloud_region"]}'
)

#####
# load dataset with test prompts
dataset = load_dataset(
    "HuggingFaceH4/ultrachat_200k",
    split="test_sft",
    cache_dir="dataset/hf_cache",
    download_mode="reuse_dataset_if_exists",
)

prompts = []
for dsp in dataset:
    if dsp["messages"][0]["role"] != "user":
        continue
    prompt = dsp["messages"][0]["content"].strip()
    if 20 < len(prompt) < MAX_LEN:
        prompts.append(prompt)

if len(prompts) == 0:
    print("Warning: no prompts loaded!")
    sys.exit("Warning: no prompts loaded!")

# random or deterministic?
random.shuffle(prompts)

# select number of prompts
prompts = prompts[:MAX_PROMPTS]
print("Send %d requests to ollama." % len(prompts))


#####
# deactivate print during measurement
def print(*args, **kwargs):
    pass


#####
test_param["proj_name"] = (
    f'{test_param["used_meas_tool"]}_{test_param["used_server"]}_{test_param["used_lifecycle"]}_{test_param["used_model"]}'
)
print("Project:", test_param["proj_name"])

response_msg = ""
first_token_time = None
numquery = 0

# start energy monitoring
print("Start energy monitoring")
energy_monitor = ZeusMonitor(gpu_indices=[0])  # monitor only for GPU[0]
# no GPU sync needed: the GPU work runs in the ollama server process, not in this one (no PyTorch needed)
energy_monitor.begin_window(test_param["proj_name"], sync_execution=False)
# ZEUS measures energy only: sample GPU/CPU utilisation during the window
util_sampler = UtilSampler()
util_sampler.start()

####
# run inference
print("Run inference")
print(f'Task: {test_param["task"]}, number of chat requests in a loop: {len(prompts)}')

start = time.time()

# run multiple queries in parallel
# ttft and tokenrate measured per query, reported as mean over all queries

test_param["chatrequ"] = PROMPT_TYPE
print(f'Chat request {numquery}: {test_param["chatrequ"]}')


def run_prompt(prompt):
    start = time.perf_counter()

    if test_param["chatrequ"] == "fixed":
        prompt = PROMPT_FIXED

    response: ChatResponse = chat(
        model=test_param["used_model"],
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        stream=True,
    )

    first_token_time = None
    token_count = 0
    response_msg = ""
    last_chunk = None

    for chunk in response:
        content = chunk["message"]["content"]

        if content:
            if first_token_time is None:
                first_token_time = time.perf_counter()

            token_count += 1
            response_msg += content

        if chunk["done"]:
            last_chunk = chunk

    last_token_time = time.perf_counter()

    # exact token count as reported by ollama in the last chunk (chunks are not always 1 token)
    if last_chunk is not None and last_chunk.get("eval_count"):
        token_count = last_chunk.get("eval_count")

    # NOTE: ttft is measured by the client = queueing time in the ollama server + model latency.
    # With OLLAMA_NUM_PARALLEL=1 most of the parallel requests wait in the queue first.
    ttft = first_token_time - start if first_token_time else None
    generation_time = last_token_time - first_token_time if first_token_time else None
    token_rate = token_count / generation_time if generation_time else None

    return {
        "prompt": prompt,
        "ttft": ttft,
        "token_rate": token_rate,
        "tokens": token_count,
        "output": response_msg,
        "stats": last_chunk,
    }


# number of parallel threads/cpus
max_workers = os.cpu_count()
if max_workers is None or max_workers == 0:
    max_workers = 4

# run list of (parallel) queries to ollama server, number of parallel threads dependent on max_workers
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    results = list(executor.map(run_prompt, prompts))

print("Run inference ... done")
####

# stop energy monitoring
util = util_sampler.stop()
result = energy_monitor.end_window(test_param["proj_name"], sync_execution=False)

#####
# reactivate print
print = builtins.print
print("Stopped energy monitoring")

####
# get results

chat_rsp_len_total = 0
print("Usable CPUs/Threads for sending queries: %d" % max_workers)
test_param["task"] = (
    f'{test_param["task"]} requ: {MAX_PROMPTS};{test_param["chatrequ"]};par.thrds<{max_workers}'
)
test_param["numrun"] = MAX_PROMPTS

# Task successful? Check content/quality of response?
for i, response_msg in enumerate(results):
    print(response_msg)
    test_param["chatresp"] = (
        response_msg["output"][:50]
        if len(response_msg["output"]) > 50
        else response_msg["output"]
    )  # chat response
    chat_rsp_len = len(response_msg["output"])  # number of characters in response
    test_param["task_result"] = f"Chat rsp len: {chat_rsp_len}"
    numquery += 1

    print("Chat response: (length: %d, number queries: %d)" % (chat_rsp_len, numquery))
    print("Last chunk:", response_msg["stats"])
    chat_rsp_len_total += chat_rsp_len

test_param["task_result"] = f"Chat rsp len: {chat_rsp_len_total}"


# calc TTFT
test_param["ttft"] = round(mean(r["ttft"] for r in results if r["ttft"] is not None), 3)
print("TTFT: ", test_param["ttft"])

# calc Tokenrate
test_param["tokenrate"] = round(
    mean(r["token_rate"] for r in results if r["token_rate"] is not None), 3
)
print("Tokens/sec: ", test_param["tokenrate"])

# ZEUS specific results
print("ZEUS monitor result:", result)

####
# store results
store_results_zeus(test_param, result, util)

####
