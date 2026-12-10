#!/bin/bash
#
# SPDX-License-Identifier: EUPL-1.2
#

# Script starts ollama server
# waits for server started
# sends requests to server

# run all in same GPU
export CUDA_VISIBLE_DEVICES=0

# default parameter
ARG_MODEL=llama3
NUM_REQU=10
MEAS_FW=cc
GPU_LOAD=ollama
ARG_FACTOR=1000
ARG_DURATION=10
ARG_TESTID=10000

# check for commandline args
for arg in "$@"; do
  case $arg in
    # both for ollama/cupy
    --measfw=*)
      MEAS_FW="${arg#*=}"
      echo "Measurement framework (cc or zeus): $MEAS_FW"
      ;;
    # both for ollama/cupy
    --gpuld=*)
      GPU_LOAD="${arg#*=}"
      echo "GPU load (ollama or cupy): $GPU_LOAD"
      ;;
    # only for ollama
    --model=*)
      ARG_MODEL="${arg#*=}"
      echo "Use Model (llama3 or nemotron-3-nano): $ARG_MODEL"
      ;;
    # both for ollama/cupy
    --numreq=*)
      NUM_REQU="${arg#*=}"
      echo "Number of requests: $NUM_REQU"
      ;;
    # only for cupy
    --factor=*)
      ARG_FACTOR="${arg#*=}"
      echo "Use factor: $ARG_FACTOR (only cupy)"
      ;;
    # only for cupy
    --duration=*)
      ARG_DURATION="${arg#*=}"
      echo "Use duration: $ARG_DURATION (only cupy)"
      ;;
    --testid=*)
      ARG_TESTID="${arg#*=}"
      echo "Testid: $ARG_TESTID"
      ;;
    *)
      ;;
  esac
done

if [ "$GPU_LOAD" = "ollama" ]; then
    # start gpu-load
    echo "Starting ollama-server (in background, on GPU[0], OLLAMA_HOST=$OLLAMA_HOST)"
    CUDA_VISIBLE_DEVICES=0 ollama serve > /tmp/ollama_auto.log 2>&1 &

    echo "Wait for server ..."
    sleep 10
    # check if server is running
    if curl -s http://$OLLAMA_HOST > /dev/null; then
        echo "Ollama server is running on $OLLAMA_HOST"
    else
        echo "Ollama server is NOT running on $OLLAMA_HOST, exit!"
        echo "Show ollama server log:"
        cat /tmp/ollama_auto.log
        exit
    fi
    echo "Already pulled models:"
    ollama list
    # check if used model is there
    if ollama list | grep $ARG_MODEL; then
        echo "Ollama model is already downloaded."
    else
        echo "Ollama model is NOT available! Please download it with ollama pull."
        exit
    fi

    # chat requests
    echo "Starting requests to ollama-server as gpu-load, on GPU[0], OLLAMA_HOST=$OLLAMA_HOST, ..."
    if [ "$MEAS_FW" = "cc" ]; then
        for ((i=1; i<=NUM_REQU; i++)); do
            # use only GPU[0]
            # requests in parallel threads
            CUDA_VISIBLE_DEVICES=0 python src/py_codecarbon_inference_ollama_multi_stream.py --model=$ARG_MODEL --testid=$ARG_TESTID
        done
    elif [ "$MEAS_FW" = "zeus" ]; then
        for ((i=1; i<=NUM_REQU; i++)); do
            # use only GPU[0]
            # requests in parallel threads
            CUDA_VISIBLE_DEVICES=0 python src/py_zeus_inference_ollama_multi_stream.py --model=$ARG_MODEL --testid=$ARG_TESTID
        done
    fi
    echo "Ollama test done."
elif [ "$GPU_LOAD" = "cupy" ]; then
    # start gpu-load
    echo "Starting cupy gpu-load ..."
    if [ "$MEAS_FW" = "cc" ]; then
        for ((i=1; i<=NUM_REQU; i++)); do
            # use only GPU[0]
            CUDA_VISIBLE_DEVICES=0 python src/py_codecarbon_inference_cupy.py --factor=$ARG_FACTOR --duration=$ARG_DURATION --testid=$ARG_TESTID
            sleep 3
        done
    elif [ "$MEAS_FW" = "zeus" ]; then
        for ((i=1; i<=NUM_REQU; i++)); do
            # use only GPU[0]
            CUDA_VISIBLE_DEVICES=0 python src/py_zeus_inference_cupy.py --factor=$ARG_FACTOR --duration=$ARG_DURATION --testid=$ARG_TESTID
        done
    fi
    echo "Cupy test done."
fi
