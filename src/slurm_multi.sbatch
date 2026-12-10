#!/bin/bash
## SBATCH directives
# Run from the repository root:  sbatch src/slurm_multi.sbatch ...   (paths like results/ and apptainer/ are relative to it)
#SBATCH --job-name=gAI-oll-cc
#SBATCH --partition=gpu-h100-short
#SBATCH --gres=gpu:1
#SBATCH --output=results/logs/slurm_job_%j.log
#SBATCH --error=results/logs/slurm_job_%j.err
#SBATCH --ntasks=1
#SBATCH --time=02:00:00

# if started on non-cluster
if [[ -z "$SLURM_JOB_ID" ]]; then
  # show help
  if [[ "$1" == "--help" ]]; then
    echo "Usage: $0 [options]"
    echo "Non-cluster, ollama: ./src/slurm_multi.sbatch --measfw=<cc|zeus> --gpuld=ollama --model=<llama3|nemotron-3-nano> --numreq=<1-n> --testid=<1-99999>"
    echo "Non-cluster, cupy: ./src/slurm_multi.sbatch --measfw=<cc|zeus> --gpuld=cupy --factor=<10-n> --duration=<1-n sec> --testid=<1-99999>"
    echo "HPC-cluster, ollama: sbatch --partition=<gpu-h100-short|gpu-a100-short> src/slurm_multi.sbatch  --measfw=<cc|zeus> --gpuld=ollama --model=<llama3|nemotron-3-nano> --numreq=<1-n>"
    echo "HPC-cluster, cupy: sbatch --partition=<gpu-h100-short|gpu-a100-short> src/slurm_multi.sbatch  --measfw=<cc|zeus> --gpuld=cupy --factor=<10-n> --duration=<1-n sec> --testid=<1-99999>"
    exit 0
  fi
  # set logpath
  LOGPATH="./results/logs"
  if [[ ! -d $LOGPATH ]]; then
    mkdir $LOGPATH
  fi
  # testid derived from logfiles, increase highest number by one
  max=9999
  for f in $LOGPATH/ws_job_*.log; do
    [[ -e "$f" ]] || continue
    n=${f##*_}
    n=${n%.log}
    (( n > max )) && max=$n
  done
  TESTID=$((max + 1))
  # set SLURM_JOB_ID (used as testid)
  SLURM_JOB_ID=$TESTID
  # set logfile
  LOGFILE="${LOGPATH}/ws_job_${SLURM_JOB_ID}.log"
  echo "Logfile: $LOGFILE"
  exec > >(tee $LOGFILE)
  exec 2> >(tee -a $LOGFILE)
fi

# Print system date and time, start
date

# list GPUS
nvidia-smi
nvidia-smi -L

# default parameter
ARG_MODEL=llama3
NUM_REQU=10
MEAS_FW=cc
GPU_LOAD=ollama
ARG_FACTOR=1000
ARG_DURATION=10
ARG_TESTID=$SLURM_JOB_ID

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
      echo "Use factor: $ARG_FACTOR"
      ;;
    # only for cupy
    --duration=*)
      ARG_DURATION="${arg#*=}"
      echo "Use duration: $ARG_DURATION"
      ;;
    --testid=*)
      ARG_TESTID="${arg#*=}"
      echo "Testid: $ARG_TESTID"
      ;;
    *)
      ;;
  esac
done

# ollama env settings
export DISABLE_OLLAMA_CLOUD=1
export OLLAMA_PORT=$((10000 + ARG_TESTID % 50000)) # use different port for each instance of this test
export OLLAMA_HOST=127.0.0.1:$OLLAMA_PORT
export OLLAMA_NUM_PARALLEL=1

# start container and script (which starts gpu-load and measurement)
apptainer exec --nv --bind .:$HOME apptainer/greenAI_py310_cuda12.sif bash src/ollama_srv_rqu.sh --testid=$ARG_TESTID --measfw=$MEAS_FW --gpuld=$GPU_LOAD --model=$ARG_MODEL --numreq=$NUM_REQU --factor=$ARG_FACTOR --duration=$ARG_DURATION

# Print system date and time, end
date
