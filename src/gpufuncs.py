#
# SPDX-License-Identifier: EUPL-1.2
#

# GPU helper functions

import os
import socket
import csv
import platform
import threading
import pynvml

from datetime import datetime


class stats:
    """result statistics"""

    def __init__(self):
        self.timestamp = ""
        self.duration = ""
        self.localhost = ""
        self.total_energy_wh_task = ""
        self.total_energy_kwh = ""
        self.gpu_energy_kwh = ""
        self.cpu_energy_kwh = ""
        self.dram_energy_kwh = ""
        self.soc_energy_kwh = ""
        self.total_co2_task = ""
        self.total_carbon_emission = ""
        self.gpu_carbon_emission = ""
        self.cpu_carbon_emission = ""
        self.gpu_util = ""
        self.cpu_util = ""
        self.gpu_model = ""
        self.cpu_model = ""
        self.gpu_count = ""
        self.cpu_count = ""
        self.loc_country = ""
        self.loc_country_code = ""
        self.loc_region = ""
        self.loc_city = ""
        self.loc_latlng = ""
        self.loc_cloud = ""
        self.loc_cld_region = ""
        self.g_co2_per_kwh = 0.0

def create_gpu_load(fs):
    """simulate cpu/gpu load"""
    import cupy as cp

    matsize = fs
    matrix_A = cp.random.rand(matsize, matsize)
    matrix_B = cp.random.rand(matsize, matsize)
    matrix_C = matrix_A @ matrix_B
    # CuPy launches kernels asynchronously: wait until the GPU is really done,
    # otherwise loop counts/timings do not reflect the work actually performed
    cp.cuda.Stream.null.synchronize()
    return matrix_C

def read_nvml_gpu_util():
    """read GPU util via pynvml"""
    util_local = dict(gpu=float("nan"), memory=0, device_count=0)
    try:
        pynvml.nvmlInit()
        util_local["device_count"] = pynvml.nvmlDeviceGetCount()
        for i in range(util_local["device_count"]):
            print(
                "pynvml: read util from device %d/%d" % (i, util_local["device_count"])
            )
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            print(
                f'GPU {i}: Utilization: {util.gpu}% | Memory: {util.memory}% | GPU count: {util_local["device_count"]}'
            )
            if i == 0:
                util_local["gpu"] = util.gpu
                util_local["memory"] = util.memory
        pynvml.nvmlShutdown()
    except pynvml.NVMLError as error:
        print(f"GPU util, NVML error: {error}")
        print("MIG mode:", pynvml.nvmlDeviceGetMigMode(handle))
    return util_local

def read_nvml_gpu_name():
    """read GPU name via pynvml"""
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    print(f"GPU Model: {gpu_name}")
    pynvml.nvmlShutdown()
    return gpu_name

def read_cpu_model():
    """read CPU model name (Linux: /proc/cpuinfo, otherwise platform.processor())"""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


class UtilSampler:
    """Samples mean GPU[0] and CPU utilisation [%] in a background thread.

    Use around the measured workload (ZEUS reports energy only, no utilisation):
        sampler = UtilSampler(); sampler.start()
        ... workload ...
        util = sampler.stop()   # {"gpu": <mean %>, "cpu": <mean %>}  (nan if no samples)
    """

    def __init__(self, interval=0.5):
        self.interval = interval
        self._gpu = []
        self._cpu = []
        self._stop = threading.Event()
        self._thread = None
        self._handle = None
        self._psutil = None

    def start(self):
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except pynvml.NVMLError as error:
            print(f"UtilSampler: NVML not available: {error}")
            self._handle = None
        try:
            import psutil  # installed as dependency of codecarbon

            psutil.cpu_percent(None)  # first call only primes the counter
            self._psutil = psutil
        except ImportError:
            self._psutil = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval):
            if self._handle is not None:
                try:
                    self._gpu.append(
                        pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                    )
                except pynvml.NVMLError:
                    pass
            if self._psutil is not None:
                self._cpu.append(self._psutil.cpu_percent(None))

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._handle is not None:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
        nan = float("nan")
        return dict(
            gpu=sum(self._gpu) / len(self._gpu) if self._gpu else nan,
            cpu=sum(self._cpu) / len(self._cpu) if self._cpu else nan,
        )


def read_geolocation():
    """find geolocation"""
    import geocoder

    # use public IP for geolocation
    geoloc = geocoder.ip("me")
    return geoloc

def get_carbonemission(country):
    """get carbon emissions"""
    # e.g. from OWID, https://github.com/owid/co2-data
    import pandas as pd
    import requests

    # get CO2 data
    url = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
    # license: https://github.com/owid/co2-data#license
    local_co2_file = "./owid-co2-data.csv"
    if not os.path.isfile(local_co2_file):
        print("OWID CO2 data not available, download it ...")
        response = requests.get(url, timeout=10)
        with open(local_co2_file, "wb") as f:
            f.write(response.content)
        print("OWID CO2 data not available, download it ... done")
    df = pd.read_csv(local_co2_file)

    # choose dataset per country
    print("Use data for country:", country)
    df_country = df[df["country"] == country]

    # use co2_per_unit_energy: annual CO₂ emissions (excluding land-use change) per unit of primary energy consumption
    # the newest year is often still empty (NaN): use the newest year that has a value
    df_lastline = df_country.dropna(subset=["co2_per_unit_energy"]).iloc[-1]
    newest_year = int(df_lastline["year"])
    co2_per_unit_energy_newest_year = float(
        df_lastline["co2_per_unit_energy"]
    )  # kg CO2 / kWh
    # NOTE: the values in the OWID csv are already given in g CO2 / kWh (e.g. Germany ~180), although the
    # codebook speaks of kg: no unit conversion. (Sanity check: ~600 Mt CO2 / ~3300 TWh = ~0.18 kg/kWh)
    gco2_per_kwh = co2_per_unit_energy_newest_year

    print(f"gCO₂/kWh for {country} for year {newest_year}: {gco2_per_kwh:.2f}")
    return gco2_per_kwh

def store_csv(test_param, stats):
    """store test parameter and results in csv"""

    print("Display used energy and emissions for inference")

    print("Results for last request:")
    print(f"  Duration [sec]: {stats.duration}")
    print(
        f"  GPU util [%]: {stats.gpu_util}, GPU device count: {stats.gpu_count}, GPU model: {stats.gpu_model}"
    )
    print(f"  Energy consumed (CPU) [kWh]: {stats.cpu_energy_kwh}")
    print(f"  Energy consumed (GPU) [kWh]: {stats.gpu_energy_kwh}")
    print(f"  Energy consumed (Total) [kWh]: {stats.total_energy_kwh}")
    print(f"  Energy consumed (Total), per query [mWh]: {stats.total_energy_wh_task}")
    print(f"  Emissions GPU [gCO₂-eq]: {stats.gpu_carbon_emission}")
    print(f"  Emissions Total [gCO₂-eq]: {stats.total_carbon_emission}")
    print(f"  Emissions Total, per query [gCO₂-eq]: {stats.total_co2_task}")
    print(
        f"  Country: {stats.loc_country}, Region: {stats.loc_region}, City: {stats.loc_city}, LatLng: {stats.loc_latlng}, Cloud: {stats.loc_cloud}, Cloud Region: {stats.loc_cld_region}"
    )

    # identical format for ZEUS and CodeCarbon in same table
    rsltheader = [
        "Timestamp Testrun",
        "Testid",
        "Project Name",
        "Measurement",
        "Used AI Server",
        "Used Model",
        "Lifecycle",
        "Country",
        "Host",
        "Task",
        "Task Result",
        "Test Duration [sec]",
        "TTFT [sec]",
        "Tokens/sec",
        "Total carbon emission [gCO₂-eq]",
        "Total CO2eq per query [gCO₂-eq]",
        "Total energy per query [mWh]",
        "Total energy [kWh]",
        "GPU energy [kWh]",
        "GPU util[%]",
        "CPU energy [kWh]",
        "CPU util [%]",
        "RAM energy [kWh]",
        "GPU model",
        "GPU count",
        "CPU model",
        "CPU count",
    ]
    newresults = [
        stats.timestamp,
        test_param["testid"],
        test_param["proj_name"],
        test_param["used_meas_tool"],
        test_param["used_server"],
        test_param["used_model"],
        test_param["used_lifecycle"],
        stats.loc_country,
        stats.localhost,
        test_param["task"],
        test_param["task_result"],
        stats.duration,
        test_param["ttft"],
        test_param["tokenrate"],
        stats.total_carbon_emission,
        stats.total_co2_task,
        stats.total_energy_wh_task,
        stats.total_energy_kwh,
        stats.gpu_energy_kwh,
        stats.gpu_util,
        stats.cpu_energy_kwh,
        stats.cpu_util,
        stats.dram_energy_kwh,
        stats.gpu_model,
        stats.gpu_count,
        stats.cpu_model,
        stats.cpu_count,
    ]

    # store results in csv
    with open(test_param["out_path"], "a", newline="", encoding="utf-8") as csvfile:
        outfile_noheader = os.path.getsize(test_param["out_path"]) == 0
        writer = csv.writer(csvfile, delimiter=",")
        if outfile_noheader:
            writer.writerow(rsltheader)
        writer.writerow(newresults)

def store_results_zeus(test_param, result, util=None):
    """sort and store results in csv-file

    util: optional {"gpu": %, "cpu": %} measured during the window (see UtilSampler).
    Without it GPU util is read once after the window (usually ~0 %), CPU util is not available.
    """
    from babel import Locale

    def country_name_from_code(code, lang="en"):
        return Locale(lang).territories.get(code.upper(), code)

    # result statistics
    zeus_stats = stats()

    # get missing values in ZEUS
    nvml_gpu_util = read_nvml_gpu_util()  # device count (+ fallback util)
    if util is not None:
        nvml_gpu_util["gpu"] = util["gpu"]  # mean over the measurement window
    nvml_gpu_name = read_nvml_gpu_name()
    geoloc = read_geolocation()

    # sorting results
    zeus_stats.timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    zeus_stats.duration = f"{result.time:.4f}"
    zeus_stats.localhost = f"{socket.gethostname()}"

    zeus_stats.total_energy_kwh = (
        f"{result.total_energy/3600000:.6f}"
        if (hasattr(result, "total_energy") and result.total_energy is not None)
        else "nan"
    )
    zeus_stats.gpu_energy_kwh = (
        f"{result.gpu_energy.get(0)/3600000:.6f}"
        if (hasattr(result, "gpu_energy") and result.gpu_energy is not None)
        else "nan"
    )
    zeus_stats.cpu_energy_kwh = (
        f"{result.cpu_energy.get(0)/3600000:.6f}"
        if (hasattr(result, "cpu_energy") and result.cpu_energy is not None)
        else "nan"
    )
    zeus_stats.dram_energy_kwh = (
        f"{result.dram_energy.get(0)/3600000:.6f}"
        if (hasattr(result, "dram_energy") and result.dram_energy is not None)
        else "nan"
    )
    zeus_stats.soc_energy_kwh = (
        f"{result.soc_energy.get(0)/3600000:.6f}"
        if (hasattr(result, "soc_energy") and result.soc_energy is not None)
        else "nan"
    )

    zeus_stats.loc_country = country_name_from_code(
        geoloc.country
    )  # use geolocation from geocoder
    zeus_stats.g_co2_per_kwh = get_carbonemission(zeus_stats.loc_country)
    zeus_stats.total_carbon_emission = (
        f"{result.total_carbon_emission}"
        if (
            hasattr(result, "total_carbon_emission")
            and result.total_carbon_emission is not None
        )
        else f"{(float(zeus_stats.total_energy_kwh)*zeus_stats.g_co2_per_kwh):.6f}"
    )
    zeus_stats.gpu_carbon_emission = (
        f"{result.gpu_carbon_emission.get(0)}"
        if (
            hasattr(result, "gpu_carbon_emission")
            and result.gpu_carbon_emission is not None
        )
        else f"{(float(zeus_stats.gpu_energy_kwh)*zeus_stats.g_co2_per_kwh):.6f}"
    )
    zeus_stats.cpu_carbon_emission = (
        f"{result.cpu_carbon_emission.get(0)}"
        if (
            hasattr(result, "cpu_carbon_emission")
            and result.cpu_carbon_emission is not None
        )
        else f"{(float(zeus_stats.cpu_energy_kwh)*zeus_stats.g_co2_per_kwh):.6f}"
    )

    zeus_stats.gpu_util = f'{nvml_gpu_util["gpu"]:.1f}'  # use gpu util from pynvml
    zeus_stats.cpu_util = f'{util["cpu"]:.1f}' if util is not None else "nan"
    zeus_stats.gpu_model = nvml_gpu_name  # use gpu name from pynvml
    zeus_stats.cpu_model = read_cpu_model()
    zeus_stats.gpu_count = (
        f'{nvml_gpu_util["device_count"]}'  # use gpu util from pynvml
    )
    zeus_stats.cpu_count = f"{os.cpu_count()}"

    zeus_stats.loc_country_code = f"{geoloc.country}"  # use geolocation from geocoder
    zeus_stats.loc_region = f"{geoloc.state}"  # use geolocation from geocoder
    zeus_stats.loc_city = f"{geoloc.city}"  # use geolocation from geocoder
    zeus_stats.loc_latlng = f"{geoloc.latlng}"  # use geolocation from geocoder
    zeus_stats.loc_cloud = ""  # not detected by ZEUS, see test_param used_cloud_*
    zeus_stats.loc_cld_region = ""

    # calc energy usage per query? token? multiplication? ..?
    if test_param["numrun"] > 0:
        zeus_stats.total_energy_wh_task = (
            f'{float(zeus_stats.total_energy_kwh)*1000000/test_param["numrun"]:.4f}'
        )
        zeus_stats.total_co2_task = (
            f'{float(zeus_stats.total_carbon_emission)/test_param["numrun"]:.6f}'
        )
    else:
        zeus_stats.total_energy_wh_task = "todo"
        zeus_stats.total_co2_task = "todo"

    ####
    store_csv(test_param, zeus_stats)

def store_results_cc(test_param, df):
    """sort and store results in csv-file"""

    # result statistics
    cc_stats = stats()

    ####
    # sorting results
    cc_stats.timestamp = df.loc[df.index[-1], "timestamp"]
    cc_stats.duration = f'{df.loc[df.index[-1],"duration"]:.4f}'
    cc_stats.localhost = f"{socket.gethostname()}"

    cc_stats.total_energy_kwh = f'{df.loc[df.index[-1],"energy_consumed"]:.6f}'
    cc_stats.gpu_energy_kwh = f'{df.loc[df.index[-1],"gpu_energy"]:.6f}'
    cc_stats.cpu_energy_kwh = f'{df.loc[df.index[-1],"cpu_energy"]:.6f}'
    cc_stats.dram_energy_kwh = f'{df.loc[df.index[-1],"ram_energy"]:.6f}'
    cc_stats.soc_energy_kwh = "nan"  # not measured by CodeCarbon

    emissions_g = df.loc[df.index[-1], "emissions"] * 1000  # "emissions" unit: kg CO₂eq
    cc_stats.total_carbon_emission = f"{emissions_g:.6f}"
    # CodeCarbon reports one carbon value per run: split it proportionally to the energy share
    total_kwh = df.loc[df.index[-1], "energy_consumed"]
    for part, col in (("gpu", "gpu_energy"), ("cpu", "cpu_energy")):
        share = df.loc[df.index[-1], col] / total_kwh if total_kwh > 0 else float("nan")
        setattr(cc_stats, f"{part}_carbon_emission", f"{emissions_g * share:.6f}")

    cc_stats.gpu_util = f'{df.loc[df.index[-1],"gpu_utilization_percent"]:.1f}'
    cc_stats.cpu_util = f'{df.loc[df.index[-1],"cpu_utilization_percent"]:.1f}'
    cc_stats.gpu_model = df.loc[df.index[-1], "gpu_model"]
    cc_stats.cpu_model = df.loc[df.index[-1], "cpu_model"]
    cc_stats.gpu_count = df.loc[df.index[-1], "gpu_count"]
    cc_stats.cpu_count = df.loc[df.index[-1], "cpu_count"]

    cc_stats.loc_country = df.loc[df.index[-1], "country_name"]
    cc_stats.loc_region = df.loc[df.index[-1], "region"]
    cc_stats.loc_city = "todo"
    cc_stats.loc_latlng = (
        f'[{df.loc[df.index[-1],"latitude"]},{df.loc[df.index[-1],"longitude"]}]'
    )
    cc_stats.loc_cloud = df.loc[df.index[-1], "cloud_provider"]
    cc_stats.loc_cld_region = df.loc[df.index[-1], "cloud_region"]

    # calc energy usage per query? token? multiplication? ..?
    if test_param["numrun"] > 0:
        cc_stats.total_energy_wh_task = (
            f'{float(cc_stats.total_energy_kwh)*1000000/test_param["numrun"]:.4f}'
        )
        cc_stats.total_co2_task = (
            f'{float(cc_stats.total_carbon_emission)/test_param["numrun"]:.6f}'
        )
    else:
        cc_stats.total_energy_wh_task = "todo"
        cc_stats.total_co2_task = "todo"

    ####
    store_csv(test_param, cc_stats)
