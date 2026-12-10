# Green AI Tools – measuring the energy use and CO₂ footprint of AI

**In one sentence:** this repository shows, step by step and with free open-source tools, how to find out
*how much electricity an AI application uses and how much CO₂ this causes* – so that AI can be made more efficient.

## Why does this exist?

Running AI models, for example a chatbot, requires powerful computer chips (GPUs) in data centres.
They use a lot of electricity, but for most AI services nobody can easily say *how much* energy a single answer
or a single task really costs. Without such numbers, energy-efficient and low-emission AI cannot be compared, improved or regulated.

This repository provides a **ready-to-use, reproducible measurement set-up** and a way to **display the results**.
It is meant to make the measurement itself easy to try, to understand and to repeat.

## Background

This repository was developed for the project

> **"Development of a study to measure and foster energy efficient and low emission artificial intelligence in the EU"**
> (**EC-CNECT/2024/OP/0066**)

as a contribution to an **online repository that provides tools and best practices for green AI applications in the EU**.
Its purpose within that repository: a practical, openly licensed example of how the energy consumption and
emissions of AI workloads can be measured, and how two widely used measurement tools (CodeCarbon and ZEUS) compare.

## What does it do?

| # | Step |
|---|---|
| 1 | **Create a workload.** Either 32 questions are sent at the same time to an AI chat model ("Ollama"), or the graphics chip is kept busy with pure calculations (CuPy). |
| 2 | **Start the "electricity meter".** Two free tools are supported: *CodeCarbon* (estimates the whole computer) and *ZEUS* (reads the graphics chip's own energy counter). |
| 3 | **Run the workload** for a few seconds or minutes. |
| 4 | **Stop the meter and convert to CO₂.** Energy (kWh) × how climate-intensive the local electricity is (grams CO₂ per kWh) = emissions. |
| 5 | **Save and show the results.** Every run adds one line to a table (CSV file) in the same format for both tools; a dashboard and notebooks turn it into tables and charts, e.g. *"one answer costs about X milliwatt-hours"*. |

Everything can be run on a normal PC with an NVIDIA graphics card or on a computing cluster (HPC) with the provided container.

## Key terms

| Term | Meaning |
|---|---|
| **AI inference** | *Using* a trained AI model (e.g. asking a chatbot a question) – as opposed to training it. |
| **GPU** | Graphics processing unit: the chip that does most of the AI calculations and most of the electricity use. |
| **kWh / mWh** | Kilowatt-hour / milliwatt-hour: units of energy. 1 kWh = 1,000,000 mWh. A LED lamp (10 W) running for 1 hour uses 0.01 kWh. |
| **CO₂-eq** | CO₂ equivalent: the climate effect of emissions, expressed as the amount of CO₂ that would have the same effect. |
| **Grid intensity** | How much CO₂ is emitted to produce 1 kWh of electricity at a place (g CO₂/kWh). Differs strongly between countries. |
| **TTFT** | Time to first token: how long the user waits until the first word of the answer appears. |
| **Tokens/s** | How quickly the model writes its answer (tokens ≈ word pieces). |
| **CodeCarbon / ZEUS** | The two measurement tools compared here. |
| **Container, Slurm** | Technical helpers for running the same set-up identically on any computer / on a shared cluster. Only needed for the technical route. |

## Where do I start?

* **No programming background:** read this page, then open the notebooks [`00_overview`](00_overview.ipynb)
  (the project explained in plain language) and [`03_analyse_results`](03_analyse_results.ipynb)
  (explore real example results with charts – no graphics card needed).
* **Want to try measuring yourself:** [`01_measure_cupy_load`](01_measure_cupy_load.ipynb) and
  [`02_measure_ollama_load`](02_measure_ollama_load.ipynb) (NVIDIA GPU required).
* **Want to run larger test series or on a cluster:** continue with the technical documentation below.

---

# Technical documentation

Evaluation of the measurement tools CodeCarbon and ZEUS, and of Streamlit as dashboard tool.

## Notebooks

Step-by-step explanations and interactive versions of the measurements are in the notebooks in the repository root (`*.ipynb`):
`00_overview` (architecture, CSV schema, plain-language introduction, known quirks), `01_measure_cupy_load`, `02_measure_ollama_load`
(both need an NVIDIA GPU) and `03_analyse_results` (works without GPU, uses `results/cc_example_emissions.csv`).

## Repository structure

```
README.md                      this page
00_overview.ipynb              project explained (plain language + technical overview)
01_measure_cupy_load.ipynb     try a measurement: GPU maths load (needs NVIDIA GPU)
02_measure_ollama_load.ipynb   try a measurement: AI chat load (needs NVIDIA GPU + Ollama)
03_analyse_results.ipynb       explore result tables and charts (no GPU needed)
src/                           scripts: measurement scripts, helpers, Slurm/shell launchers, Streamlit dashboard
apptainer/                     container definition (reproducible environment)
results/                       measurement results (CSV) and logs
requirements.txt, LICENSES/    Python packages, licence text
```

All commands below are run from the **repository root**.


## Short Introduction

This test setup includes a definition file for an apptainer container which can be started on a cluster or a workstation.

For energy measurement, tools CodeCarbon and ZEUS can be used.

For creation of significant GPU-load two possibilities are supported:
* creation of multiple parallel chat requests to an ollama server
  * with fixed (always identical) prompts
  * with random prompts from Ultrachat
  * Ollama server and ollama client requests are run within same container.
* matrix multiplications (cupy) for a specified duration

For this setup no separate API-keys are necessary. Codecarbon delivers carbon emission values itself. For ZEUS separate sample data are downloaded from OWID (only yearly values).

## Evaluation with Apptainer (on workstation or HPC-Cluster)

Apptainer container greenAI_py310_cuda12.sif has following installed:
* python 3.10
* cuda 12.2
* python packages from requirements.txt

License table:
| Requirement | License | Commercial use |
|---|---|---|
| [CodeCarbon 3.2.3](https://github.com/mlco2/codecarbon/blob/master/LICENSE) | MIT | Yes |
| [Zeus 0.15.0](https://github.com/ml-energy/zeus) | Apache-2.0 | Yes |
| [Streamlit 1.55.0](https://github.com/streamlit/streamlit) | Apache-2.0 | Yes |
| [Ollama Python 0.6.1](https://github.com/ollama/ollama-python/blob/main/LICENSE) | MIT | Yes |
| [CuPy 14.1.1](https://github.com/cupy/cupy) | MIT | Yes |
| [pandas 2.3.3](https://github.com/pandas-dev/pandas/blob/main/LICENSE) | BSD-3-Clause | Yes |
| [Requests 2.34.2](https://github.com/psf/requests) | Apache-2.0 | Yes |
| [Geocoder 1.38.1](https://github.com/DenisCarriere/geocoder) | MIT | Yes |
| [Babel 2.18.0](https://github.com/python-babel/babel/blob/master/LICENSE) | BSD-3-Clause | Yes |
| [Hugging Face Datasets 5.0.0](https://github.com/huggingface/datasets) | Apache-2.0 | Yes |
| [Matplotlib 3.10.9](https://matplotlib.org/stable/project/license.html) | PSF-style, OSI-approved | Yes |
| [OWID](https://github.com/owid/co2-data#license)) | CCBY 4.0 | Yes |

See also greenAI_py310_cuda12.def.

From the repository root, the container is built with:

```bash
apptainer build ./apptainer/greenAI_py310_cuda12.sif ./apptainer/greenAI_py310_cuda12.def
```

NOTE: PyTorch is not part of the container. The ZEUS scripts synchronise the GPU via CuPy (or not at all for the Ollama load, where the GPU work runs in the Ollama process), so torch is not needed. This keeps the container much smaller. The container build was re-tested without torch (Apptainer 1.6.0).

The container is started with (for interactive shell):

```bash
apptainer shell --nv --bind .:$HOME apptainer/greenAI_py310_cuda12.sif
```

Inside apptainer start ollama server and pull required models. These should be stored in .ollama (host). Pull should be necessary only once.

```bash
ollama serve > /tmp/ollama.log 2>&1 &
ollama pull <model>
ollama list
```
Available models can be found here: https://ollama.com/search.
In this project you can use the following tested models: llama3, nemotron-3-nano.

An example testrun on workstation (**NOT** from within the container, but in a separate local terminal) looks like this:

```bash
./src/slurm_multi.sbatch --measfw=cc --gpuld=ollama --model=llama3 --numreq=10
```

NOTE: `--numreq` specifies the number of complete measurement runs, not the total number of individual Ollama requests. Each measurement run sends `MAX_PROMPTS` prompts (32 by default), so `--numreq=10` processes 320 prompts and produces 10 measurement results. Since `OLLAMA_NUM_PARALLEL=1`, Ollama processes the queued requests serially. To process exactly 10 prompts, set `MAX_PROMPTS = 10` in the corresponding Python script and use `--numreq=1`.

Created logs are stored in: ./results/logs

Measured results are stored in: ./results

All tests store results in a comparable format (energymeas_cp_<date>.csv,energymeas_oll_<date>.csv).

Codecarbon creates in addition a separate csv-file (cc_inf_cupy_<date>.csv,cc_inf_oll_<date>.csv).

## Evaluation with Apptainer and SLURM (HPC-Cluster)

Scripts are started with sbatch <script.sbatch>. As parameter the gpu-partition can be specified (e.g. --partition=gpu-h100-short).

An example testrun looks like this:

```bash
sbatch --partition=gpu-h100-short src/slurm_multi.sbatch --measfw=zeus --gpuld=ollama --model=llama3 --numreq=10
```

Created logs are stored in: ./results/logs

Measured results are stored in: ./results

All tests store results in a comparable format (energymeas_cp_<date>.csv,energymeas_oll_<date>.csv).

Codecarbon creates in addition a separate csv-file (cc_inf_cupy_<date>.csv,cc_inf_oll_<date>.csv).


### Starting all different testruns from one file

Parameters (optional):
* `--partition`: Slurm GPU partition, specified before the script name on a cluster (for example, `gpu-h100-short` or `gpu-a100-short`)
* `--measfw`: Measurement framework (`cc` or `zeus`; default: `cc`)
* `--gpuld`: GPU load (`ollama` or `cupy`; default: `ollama`)
* `--numreq`: Number of complete measurement runs (default: `10`)
* `--model`: Ollama model (`llama3` or `nemotron-3-nano`; default: `llama3`). Models must be pulled manually in advance.
* `--factor`: Matrix size for CuPy (default: `1000`)
* `--duration`: CuPy multiplication duration in seconds (default: `10`)
* `--testid`: Test ID used in results and for the Ollama port (default: Slurm job ID or an automatically generated local ID)
* `--help`: Show usage information when running the script locally

```bash
sbatch src/slurm_multi.sbatch
```

```bash
sbatch --partition=gpu-h100-short src/slurm_multi.sbatch --measfw=zeus --gpuld=cupy --factor=1000 --duration=10 --numreq=1
```

```bash
sbatch --partition=gpu-a100-short src/slurm_multi.sbatch --measfw=cc --gpuld=cupy --factor=100 --duration=60 --numreq=1
```

```bash
sbatch --partition=gpu-a100-short src/slurm_multi.sbatch --measfw=cc --gpuld=ollama --model=nemotron-3-nano --numreq=1
```

```bash
sbatch --partition=gpu-h100-short src/slurm_multi.sbatch --measfw=zeus --gpuld=ollama --model=llama3 --numreq=10
```

### Parallel requests to ollama server, with prompts from Ultrachat

The "multi_stream" scripts run multiple parallel requests to ollama.

Available parameters (inside the python files in `src/`):
* PROMPT_TYPE: e.g. random, prompt is "fixed" (predefined,identical) or "random" (input from ultrachat dataset, differs for each query)
* MAX_PROMPTS: e.g. 32, number of prompts in parallel (depending on number of available CPUs/threads)
* MAX_LEN: e.g. 200, maximum length of input prompts from ultrachat dataset

With this example 32 parallel requests with less than 200 chars are sent to ollama with only one result line in csv-table.

An example testrun looks like this:

```bash
sbatch --partition=gpu-h100-short src/slurm_multi.sbatch --measfw=cc --gpuld=ollama --model=llama3 --numreq=1
```

## Results

Results from testruns are stored in csv-files in: ./results

Notes on the measured values:
* **TTFT** is measured by the client, i.e. it includes the time a request waits in the Ollama queue (with `OLLAMA_NUM_PARALLEL=1` most of the 32 parallel requests wait first). It is therefore a "user-perceived" time, not pure model latency. Token counts are taken from Ollama's own `eval_count`.
* **GPU util / CPU util** of ZEUS runs are the mean over the measurement window (sampled every 0.5 s with NVML / psutil).
* ZEUS only measures GPU[0]; CodeCarbon's total additionally contains CPU and RAM estimates. Compare the *GPU energy* columns when comparing the tools.
* The carbon factor for ZEUS runs comes from OWID (latest year with data, g CO₂ per kWh of primary energy), CodeCarbon uses its own regional data. CodeCarbon's single emission value is split into GPU/CPU parts proportionally to their energy.

All tests store results in a comparable format for Codecarbon/Zeus and Ollama/Cupy (energymeas_cp_<date>.csv,energymeas_oll_<date>.csv).

Codecarbon creates in addition a separate csv-file (cc_inf_cupy_<date>.csv,cc_inf_oll_<date>.csv).


For easy inspection, the results can be visualized using a Streamlit dashboard. The dashboard opens in a web browser and is started with the following command inside the Apptainer container:

```bash
streamlit run src/strlit_dashboard_csv.py
```
For running dashboard create and activate a local python-venv with streamlit installed.

Inside the dashboard, csv-files can be selected. Results are presented as tables and diagrams.


## License

This software is licensed under the European Union Public Licence
Version 1.2 (EUPL-1.2). See LICENSES/EUPL-1.2.txt.