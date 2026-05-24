#!/usr/bin/env python
# coding: utf-8

# In[1]:


import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

OUTPUT_DIR = Path("thesis_sim_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)

print("Environment is ready.")


# In[2]:


# ============================================================
# Cell 2: Literature-bounded compositional scenario inputs
# ============================================================
# Values are in wt.%.
#
# Important:
# These are representative scenario inputs, not measured industrial batch chemistries.
# They are used to instantiate the reduced-order material chain:
# composition -> descriptors -> material indicators -> machining multipliers.

MATERIAL_COMPOSITIONS = {
    "S0_baseline": {
        "C": 3.35,
        "Si": 2.10,
        "Mn": 0.55,
        "S": 0.080,
        "P": 0.060,
        "Cu": 0.20,
        "Sn": 0.030,
        "Cr": 0.080,
        "Ni": 0.100,
        "Mo": 0.020,
        "V": 0.010,
        "Ti": 0.010,
    },

    "S1_CE_matrix_drift": {
        "C": 3.45,
        "Si": 2.35,
        "Mn": 0.56,
        "S": 0.075,
        "P": 0.070,
        "Cu": 0.22,
        "Sn": 0.033,
        "Cr": 0.085,
        "Ni": 0.105,
        "Mo": 0.020,
        "V": 0.010,
        "Ti": 0.010,
    },

    "S2_local_heterogeneity": {
        "C": 3.34,
        "Si": 2.08,
        "Mn": 0.42,
        "S": 0.120,
        "P": 0.105,
        "Cu": 0.21,
        "Sn": 0.032,
        "Cr": 0.085,
        "Ni": 0.100,
        "Mo": 0.020,
        "V": 0.012,
        "Ti": 0.012,
    },

    "S3_residual_hardening": {
        "C": 3.32,
        "Si": 2.02,
        "Mn": 0.62,
        "S": 0.075,
        "P": 0.070,
        "Cu": 0.48,
        "Sn": 0.080,
        "Cr": 0.180,
        "Ni": 0.260,
        "Mo": 0.060,
        "V": 0.030,
        "Ti": 0.025,
    },

    "S4_combined_adverse": {
        "C": 3.42,
        "Si": 2.28,
        "Mn": 0.45,
        "S": 0.115,
        "P": 0.110,
        "Cu": 0.46,
        "Sn": 0.075,
        "Cr": 0.170,
        "Ni": 0.240,
        "Mo": 0.055,
        "V": 0.030,
        "Ti": 0.025,
    },
}

SCENARIO_ORDER = list(MATERIAL_COMPOSITIONS.keys())

composition_df = (
    pd.DataFrame.from_dict(MATERIAL_COMPOSITIONS, orient="index")
    .reset_index()
    .rename(columns={"index": "scenario"})
)

composition_df.round(4)


# In[3]:


# ============================================================
# Cell 3: Scenario construction basis table
# ============================================================
# This table documents the modelling logic behind each compositional scenario.
# It is mainly used for thesis documentation / appendix, not for numerical calculation.

COMPOSITION_BASIS = [
    {
        "scenario": "S0_baseline",
        "role": "Reference material state",
        "main_compositional_tendency": "Nominal grey cast iron condition",
        "modelling_basis": (
            "C and Si are kept within ordinary grey cast iron levels. "
            "S, P and residual elements are set as baseline values. "
            "This case provides the reference for CE, Mn/S balance, residual hardening "
            "and local heterogeneity indices."
        ),
        "thesis_interpretation": (
            "S0 is used as the reference condition against which all material-derived "
            "descriptor changes and production-flow effects are evaluated."
        ),
    },
    {
        "scenario": "S1_CE_matrix_drift",
        "role": "Batch-level drift scenario",
        "main_compositional_tendency": "Moderate C-Si-P / CE shift",
        "modelling_basis": (
            "C, Si and P are increased moderately to create a CE-related shift. "
            "Residual and local-heterogeneity elements remain close to the baseline. "
            "The scenario is intended to represent a continuous graphite/matrix or "
            "machinability drift rather than a discrete defect condition."
        ),
        "thesis_interpretation": (
            "S1 represents a continuous material-response drift. Its main expected effect "
            "is a change in effective processing time and moderate wear amplification."
        ),
    },
    {
        "scenario": "S2_local_heterogeneity",
        "role": "Local heterogeneity-sensitive scenario",
        "main_compositional_tendency": "Elevated S and P with shifted Mn/S balance",
        "modelling_basis": (
            "S and P are increased and the Mn/S balance is shifted relative to the baseline. "
            "This is used to represent higher risk of sulphide-related heterogeneity, "
            "phosphide/steadite-related local hard features and segregation-sensitive disturbances."
        ),
        "thesis_interpretation": (
            "S2 represents an event-sensitive material state. Its main expected effect is "
            "increased stochastic incident intensity and output variability rather than a large "
            "uniform increase in average processing time."
        ),
    },
    {
        "scenario": "S3_residual_hardening",
        "role": "Residual hardening scenario",
        "main_compositional_tendency": "Increased Cu, Sn, Cr, Ni, Mo, V and Ti",
        "modelling_basis": (
            "Residual and carbide-forming elements are increased as a group while S and P "
            "remain controlled. This is used to represent scrap-related residual accumulation, "
            "pearlite stabilization, hard-phase tendency and higher tool-life consumption."
        ),
        "thesis_interpretation": (
            "S3 represents a wear-sensitive material state. Its main expected effect is "
            "increased wear amplification and reduced effective tool life, especially at OP30."
        ),
    },
    {
        "scenario": "S4_combined_adverse",
        "role": "Upper-bound stress case",
        "main_compositional_tendency": "Combined CE drift, local heterogeneity and residual hardening",
        "modelling_basis": (
            "This scenario combines the main adverse tendencies from S1, S2 and S3. "
            "It is included to test the upper response of the reduced-order model."
        ),
        "thesis_interpretation": (
            "S4 is not interpreted as a typical industrial grey cast iron state. "
            "It is retained as a stress-test case for sensitivity and robustness analysis."
        ),
    },
]

composition_basis_df = pd.DataFrame(COMPOSITION_BASIS)

composition_basis_df


# In[4]:


# ============================================================
# Cell 4: Material-chain calculation functions
# ============================================================
# This cell defines the reduced-order propagation path:
#
# composition
# -> composition descriptors
# -> material-response indicators
# -> operation-specific machining multipliers
#
# The coefficients used here are modelling parameters.
# They are not experimentally fitted constants.

# ------------------------------------------------------------
# 4.1 Basic helper functions
# ------------------------------------------------------------

def carbon_equivalent(comp):
    """
    CE = C + (Si + P) / 3
    """
    return comp["C"] + (comp["Si"] + comp["P"]) / 3.0


def safe_ratio(a, b, eps=1e-9):
    """
    Avoid division by zero.
    """
    return a / max(b, eps)


def positive_excess(value, base, scale, cap=3.0):
    """
    E_j+ = max(0, (x_j - x_j0) / s_j)

    The cap prevents extreme values in this reduced-order model.
    It is a modelling guardrail, not a physical limit.
    """
    return min(max(0.0, (value - base) / scale), cap)


def clip(value, lower, upper):
    """
    Keep reduced-order multipliers within reasonable modelling bounds.
    """
    return min(max(value, lower), upper)


# ------------------------------------------------------------
# 4.2 Baseline values
# ------------------------------------------------------------

BASE_COMP = MATERIAL_COMPOSITIONS["S0_baseline"]
BASE_CE = carbon_equivalent(BASE_COMP)
BASE_MN_S = safe_ratio(BASE_COMP["Mn"], BASE_COMP["S"])


# ------------------------------------------------------------
# 4.3 Scaling factors and weights
# ------------------------------------------------------------
# These are normalization and weighting parameters used by the reduced-order model.
# They should be documented in the thesis appendix.

SCALING_FACTORS = {
    "CE": 0.15,
    "S": 0.035,
    "P": 0.035,
    "Cu": 0.25,
    "Sn": 0.040,
    "Cr": 0.080,
    "Ni": 0.160,
    "Mo": 0.040,
    "V": 0.020,
    "Ti": 0.020,
}

RESIDUAL_WEIGHTS = {
    "Cu": 0.35,
    "Sn": 0.55,
    "Cr": 0.45,
    "Ni": 0.20,
    "Mo": 0.35,
    "V": 0.25,
    "Ti": 0.20,
}

LOCAL_WEIGHTS = {
    "MnS": 0.45,
    "S": 0.30,
    "P": 0.25,
}


# ------------------------------------------------------------
# 4.4 Composition -> descriptors
# ------------------------------------------------------------

def composition_to_descriptors(comp):
    """
    Convert a compositional scenario into reduced composition descriptors.
    """

    ce = carbon_equivalent(comp)

    # Batch-level drift index based on CE deviation from baseline.
    # I_drift = |(CE - CE0) / s_CE|
    i_drift = abs((ce - BASE_CE) / SCALING_FACTORS["CE"])

    # Mn/S imbalance relative to baseline.
    # I_Mn/S = |ln((Mn/S)/(Mn/S)_0)|
    mn_s_ratio = safe_ratio(comp["Mn"], comp["S"])
    i_mn_s = abs(np.log(mn_s_ratio / BASE_MN_S))

    # Positive excess of sulphur and phosphorus
    s_plus = positive_excess(comp["S"], BASE_COMP["S"], SCALING_FACTORS["S"])
    p_plus = positive_excess(comp["P"], BASE_COMP["P"], SCALING_FACTORS["P"])

    # Positive excess terms for residual hardening elements
    residual_excess = {}
    for element in RESIDUAL_WEIGHTS.keys():
        residual_excess[f"{element}_plus"] = positive_excess(
            value=comp[element],
            base=BASE_COMP[element],
            scale=SCALING_FACTORS[element],
            cap=3.0
        )

    # Residual hardening index:
    # I_res = sum_j w_j E_j+
    i_res = sum(
        RESIDUAL_WEIGHTS[element] * residual_excess[f"{element}_plus"]
        for element in RESIDUAL_WEIGHTS.keys()
    )

    # Local heterogeneity index:
    # I_local = a I_Mn/S + b S+ + c P+
    i_local = (
        LOCAL_WEIGHTS["MnS"] * i_mn_s
        + LOCAL_WEIGHTS["S"] * s_plus
        + LOCAL_WEIGHTS["P"] * p_plus
    )

    return {
        "CE": ce,
        "I_drift": i_drift,
        "Mn_S_ratio": mn_s_ratio,
        "I_Mn_S": i_mn_s,
        "S_plus": s_plus,
        "P_plus": p_plus,
        "I_res": i_res,
        "I_local": i_local,
        **residual_excess,
    }


# ------------------------------------------------------------
# 4.5 Descriptors -> material-response indicators
# ------------------------------------------------------------

def descriptors_to_material_indicators(desc):
    """
    Convert descriptors into relative material-response indicators.

    H_star:
        relative hardness / hard-phase tendency factor

    M_star:
        relative machining difficulty factor

    These are not absolute Brinell hardness, tensile strength, or elastic modulus.
    """

    i_drift = desc["I_drift"]
    i_res = desc["I_res"]
    i_local = desc["I_local"]

    H_star = (
        1.0
        + 0.025 * i_drift
        + 0.060 * i_res
        + 0.015 * i_local
    )

    M_star = (
        1.0
        + 0.045 * i_drift
        + 0.040 * i_res
        + 0.010 * i_local
    )

    return {
        "I_drift": i_drift,
        "I_res": i_res,
        "I_local": i_local,
        "H_star": H_star,
        "M_star": M_star,
    }


# ------------------------------------------------------------
# 4.6 Operation sensitivity coefficients
# ------------------------------------------------------------
# ktime modifies effective processing time.
# kwear modifies tool-life consumption.
# lambda_mult modifies stochastic incident intensity.

OP_SENSITIVITY = {
    "OP10": {
        "time_drift": 0.050,
        "time_local": 0.006,
        "time_res": 0.012,

        "wear_drift": 0.060,
        "wear_local": 0.010,
        "wear_res": 0.045,

        "lambda_drift": 0.15,
        "lambda_local": 0.25,
        "lambda_res": 0.08,
    },

    "OP20": {
        "time_drift": 0.025,
        "time_local": 0.006,
        "time_res": 0.015,

        "wear_drift": 0.040,
        "wear_local": 0.020,
        "wear_res": 0.070,

        "lambda_drift": 0.15,
        "lambda_local": 1.00,
        "lambda_res": 0.12,
    },

    "OP30": {
        "time_drift": 0.040,
        "time_local": 0.004,
        "time_res": 0.018,

        "wear_drift": 0.055,
        "wear_local": 0.018,
        "wear_res": 0.150,

        "lambda_drift": 0.12,
        "lambda_local": 0.65,
        "lambda_res": 0.10,
    },
}


# ------------------------------------------------------------
# 4.7 Material indicators -> operation multipliers
# ------------------------------------------------------------

def material_indicators_to_operation_multipliers(indicators, op_name):
    """
    Convert material-response indicators into operation-specific machining multipliers.
    """

    s = OP_SENSITIVITY[op_name]

    i_drift = indicators["I_drift"]
    i_res = indicators["I_res"]
    i_local = indicators["I_local"]

    ktime = (
        1.0
        + s["time_drift"] * i_drift
        + s["time_local"] * i_local
        + s["time_res"] * i_res
    )

    kwear = (
        1.0
        + s["wear_drift"] * i_drift
        + s["wear_local"] * i_local
        + s["wear_res"] * i_res
    )

    lambda_mult = (
        1.0
        + s["lambda_drift"] * i_drift
        + s["lambda_local"] * i_local
        + s["lambda_res"] * i_res
    )

    # Reduced-order guardrails.
    # These prevent the scenario model from producing unrealistically large effects
    # before empirical calibration is available.
    ktime = clip(ktime, 1.0, 1.25)
    kwear = clip(kwear, 1.0, 1.60)
    lambda_mult = clip(lambda_mult, 1.0, 4.0)

    return {
        "ktime": ktime,
        "kwear": kwear,
        "lambda_mult": lambda_mult,
    }


print("Cell 4 completed: material-chain functions are ready.")
print(f"Baseline CE = {BASE_CE:.4f}")
print(f"Baseline Mn/S ratio = {BASE_MN_S:.4f}")


# In[5]:


parameter_status_rows = [
    {
        "parameter_group": "CE formula",
        "status": "Literature-supported descriptor",
        "basis": "Carbon equivalent concept in cast iron; C-Si-P combined influence.",
        "calibration_need": "Formula can remain; effect size should be calibrated if absolute prediction is required."
    },
    {
        "parameter_group": "Mn/S imbalance",
        "status": "Mechanism-informed descriptor",
        "basis": "Mn-S balance, sulphide formation and graphite/microstructure influence.",
        "calibration_need": "Scaling and threshold should be calibrated using chemistry and microstructure data."
    },
    {
        "parameter_group": "Positive excess scaling factors",
        "status": "Modelling normalization constants",
        "basis": "Used to normalize deviations from baseline composition.",
        "calibration_need": "Should be calibrated using measured batch chemistry and material-response data."
    },
    {
        "parameter_group": "Residual hardening weights",
        "status": "Assumed modelling weights",
        "basis": "Reflect relative contribution of residual elements to hardening tendency.",
        "calibration_need": "Should be calibrated using hardness, microstructure and tool-life data."
    },
    {
        "parameter_group": "Local heterogeneity weights",
        "status": "Assumed modelling weights",
        "basis": "Reflect assumed relative roles of Mn/S imbalance, S excess and P excess.",
        "calibration_need": "Should be calibrated using inclusion, segregation, incident and quality data."
    },
    {
        "parameter_group": "Operation sensitivity coefficients",
        "status": "Assumed sensitivity coefficients",
        "basis": "Represent relative sensitivity of OP10, OP20 and OP30 to material-response modes.",
        "calibration_need": "Should be calibrated using machining tests, tool-change records, incidents and cycle-time data."
    },
    {
        "parameter_group": "Multiplier guardrails",
        "status": "Modelling bounds",
        "basis": "Prevent extreme behaviour before empirical calibration.",
        "calibration_need": "Should be replaced by empirical parameter ranges when data are available."
    },
]

parameter_status_df = pd.DataFrame(parameter_status_rows)
parameter_status_df


# In[6]:


# ============================================================
# Cell 5: Generate descriptor, indicator and multiplier tables
# ============================================================

descriptor_rows = []
indicator_rows = []
multiplier_rows = []

SCENARIOS_COMPOSITION_DERIVED = {}

for scenario_name in SCENARIO_ORDER:
    comp = MATERIAL_COMPOSITIONS[scenario_name]

    # 1. Composition -> descriptors
    desc = composition_to_descriptors(comp)

    desc_row = {"scenario": scenario_name}
    desc_row.update(desc)
    descriptor_rows.append(desc_row)

    # 2. Descriptors -> material-response indicators
    indicators = descriptors_to_material_indicators(desc)

    ind_row = {"scenario": scenario_name}
    ind_row.update(indicators)
    indicator_rows.append(ind_row)

    # 3. Material-response indicators -> operation-specific multipliers
    SCENARIOS_COMPOSITION_DERIVED[scenario_name] = {}

    for op_name in ["OP10", "OP20", "OP30"]:
        multipliers = material_indicators_to_operation_multipliers(
            indicators=indicators,
            op_name=op_name
        )

        SCENARIOS_COMPOSITION_DERIVED[scenario_name][op_name] = multipliers

        mult_row = {
            "scenario": scenario_name,
            "operation": op_name,
        }
        mult_row.update(multipliers)
        multiplier_rows.append(mult_row)

descriptor_df = pd.DataFrame(descriptor_rows)
indicator_df = pd.DataFrame(indicator_rows)
multiplier_df = pd.DataFrame(multiplier_rows)

# This dictionary will be used directly by the SimPy simulations.
SCENARIOS = SCENARIOS_COMPOSITION_DERIVED

print("Cell 5 completed: material-chain tables are ready.")
print(f"Number of scenarios: {len(SCENARIOS)}")
print(f"Number of operation multiplier rows: {len(multiplier_df)}")


# In[7]:


# ============================================================
# Cell 6: View compact descriptor and material-indicator table
# ============================================================

descriptor_indicator_table = descriptor_df[
    [
        "scenario",
        "CE",
        "I_drift",
        "Mn_S_ratio",
        "I_Mn_S",
        "S_plus",
        "P_plus",
        "I_res",
        "I_local"
    ]
].merge(
    indicator_df[
        [
            "scenario",
            "H_star",
            "M_star"
        ]
    ],
    on="scenario",
    how="left"
)

descriptor_indicator_table.round(4)


# In[8]:


# ============================================================
# Cell 7: View operation-specific machining multipliers
# ============================================================

multiplier_table = multiplier_df.copy()

multiplier_table["scenario_short"] = multiplier_table["scenario"].map({
    "S0_baseline": "S0 baseline",
    "S1_CE_matrix_drift": "S1 CE/matrix drift",
    "S2_local_heterogeneity": "S2 local heterogeneity",
    "S3_residual_hardening": "S3 residual hardening",
    "S4_combined_adverse": "S4 combined adverse",
})

multiplier_table = multiplier_table[
    [
        "scenario_short",
        "operation",
        "ktime",
        "kwear",
        "lambda_mult"
    ]
]

multiplier_table.round(4)


# In[9]:


get_ipython().run_line_magic('pip', 'install openpyxl')


# In[10]:


import openpyxl
print("openpyxl is ready.")


# In[11]:


# ============================================================
# Cell 8: Prepare thesis tables and export material-chain results
# ============================================================

# Table 4.1: representative compositional scenario inputs
table_4_1_composition = composition_df.copy()

table_4_1_composition["scenario"] = table_4_1_composition["scenario"].map({
    "S0_baseline": "S0 baseline",
    "S1_CE_matrix_drift": "S1 CE/matrix drift",
    "S2_local_heterogeneity": "S2 local heterogeneity",
    "S3_residual_hardening": "S3 residual hardening",
    "S4_combined_adverse": "S4 combined adverse",
})

# Table 4.2: compact descriptor and indicator table
table_4_2_descriptors = descriptor_indicator_table[
    [
        "scenario",
        "CE",
        "I_drift",
        "Mn_S_ratio",
        "I_Mn_S",
        "I_res",
        "I_local",
        "H_star",
        "M_star"
    ]
].copy()

table_4_2_descriptors["scenario"] = table_4_2_descriptors["scenario"].map({
    "S0_baseline": "S0 baseline",
    "S1_CE_matrix_drift": "S1 CE/matrix drift",
    "S2_local_heterogeneity": "S2 local heterogeneity",
    "S3_residual_hardening": "S3 residual hardening",
    "S4_combined_adverse": "S4 combined adverse",
})

# Table 4.3: operation-specific machining multipliers
table_4_3_multipliers = multiplier_table.copy()

# Export all material-chain tables
output_path = OUTPUT_DIR / "material_chain_results.xlsx"

with pd.ExcelWriter(output_path) as writer:
    table_4_1_composition.round(4).to_excel(writer, sheet_name="Table_4_1_composition", index=False)
    table_4_2_descriptors.round(4).to_excel(writer, sheet_name="Table_4_2_descriptors", index=False)
    table_4_3_multipliers.round(4).to_excel(writer, sheet_name="Table_4_3_multipliers", index=False)

    # Appendix/detail tables
    composition_basis_df.to_excel(writer, sheet_name="Appendix_basis", index=False)
    descriptor_df.round(4).to_excel(writer, sheet_name="Appendix_full_descriptors", index=False)
    indicator_df.round(4).to_excel(writer, sheet_name="Appendix_indicators", index=False)
    multiplier_df.round(4).to_excel(writer, sheet_name="Appendix_raw_multipliers", index=False)

print(f"Saved material-chain results to: {output_path}")


# In[12]:


# ============================================================
# Cell 9: SimPy simulation setup and baseline machining inputs
# ============================================================

# Import SimPy. If it is not installed in the current environment, install it.
try:
    import simpy
except ModuleNotFoundError:
    import sys
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "simpy"])
    import simpy

import random

# ------------------------------------------------------------
# Simulation settings
# ------------------------------------------------------------

SIM_TIME = 8 * 3600          # 8-hour shift, seconds
BUFFER_CAPACITY = 10         # finite buffer size, parts
SAMPLE_INTERVAL = 30         # state-monitoring interval, seconds

# Use this first for testing.
# Later, after the model works, we will increase to 200.
N_REP_TEST = 20

# ------------------------------------------------------------
# Baseline operation parameters
# ------------------------------------------------------------
# Unit convention:
# cut_time, aux_time, setup_alloc, tool_life, tool_change_time, incident_mean are in seconds.
# lambda0 is incidents per cutting hour.

OP_PARAMS = {
    "OP10": {
        "cut_time": 6.38,
        "aux_time": 5.00,
        "setup_alloc": 9.00,
        "tool_life": 11 * 60,
        "tool_change_time": 60,
        "lambda0": 0.10,
        "incident_mean": 120
    },

    "OP20": {
        "cut_time": 2.29,
        "aux_time": 4.00,
        "setup_alloc": 6.30,
        "tool_life": 10 * 60,
        "tool_change_time": 30,
        "lambda0": 0.10,
        "incident_mean": 180
    },

    "OP30": {
        "cut_time": 528.00,
        "aux_time": 0.00,
        "setup_alloc": 9.00,
        "tool_life": 1439.00,
        "tool_change_time": 500,
        "lambda0": 0.083,
        "incident_mean": 300
    }
}

# Case A: configured bottleneck line
STATION_CAPACITY_CASE_A = {
    "OP10": 1,
    "OP20": 1,
    "OP30": 1
}

STATE_TYPES = ["busy", "blocked", "starved", "tool_change", "incident"]

print("Cell 9 completed: simulation setup is ready.")
print(f"Simulation time: {SIM_TIME/3600:.1f} hours")
print(f"Buffer capacity: {BUFFER_CAPACITY} parts")
print(f"Scenarios available: {list(SCENARIOS.keys())}")


# In[13]:


# ============================================================
# Cell 10: SimPy core model functions
# ============================================================

class StationWorker:
    """
    One processing resource within a station.

    For Case A, each station has one worker.
    For Case B / Case C, OP30 may have multiple parallel workers.
    """

    def __init__(
        self,
        env,
        station,
        worker_id,
        input_store,
        output_store,
        op_params,
        scenario_params,
        rng,
        sink=None
    ):
        self.env = env
        self.station = station
        self.worker_id = worker_id
        self.name = f"{station}_{worker_id}"

        self.input_store = input_store
        self.output_store = output_store
        self.op_params = op_params
        self.scenario_params = scenario_params
        self.rng = rng
        self.sink = sink

        self.current_state = "starved"
        self.tool_consumed = 0.0

        self.parts_processed = 0
        self.tool_changes = 0
        self.incidents = 0

        self.process = env.process(self.run())

    def run(self):
        while True:
            # 1. Wait for input
            self.current_state = "starved"
            part = yield self.input_store.get()

            # 2. Process part
            self.current_state = "busy"

            ktime = self.scenario_params["ktime"]
            kwear = self.scenario_params["kwear"]
            lambda_mult = self.scenario_params["lambda_mult"]

            cut_time_nom = self.op_params["cut_time"]
            aux_time_nom = self.op_params["aux_time"]
            setup_alloc = self.op_params["setup_alloc"]

            # Material-dependent effective cutting / auxiliary time.
            # Setup allocation is kept constant.
            cut_time_eff = cut_time_nom * ktime
            aux_time_eff = aux_time_nom * ktime

            # Small natural process noise, independent of material scenario.
            noise = self.rng.triangular(0.98, 1.00, 1.02)

            processing_time = (cut_time_eff + aux_time_eff) * noise + setup_alloc

            yield self.env.timeout(processing_time)
            self.parts_processed += 1

            # 3. Tool-life consumption
            # Equivalent to T_eff = T_nom / k_wear,
            # while also allowing longer effective cutting time to consume more tool life.
            self.tool_consumed += cut_time_eff * kwear

            if self.tool_consumed >= self.op_params["tool_life"]:
                self.current_state = "tool_change"
                yield self.env.timeout(self.op_params["tool_change_time"])
                self.tool_changes += 1

                # Preserve possible over-consumption beyond one tool life.
                self.tool_consumed = self.tool_consumed - self.op_params["tool_life"]

            # 4. Stochastic incident
            # lambda0 is incidents per cutting hour.
            lambda_eff = self.op_params["lambda0"] * lambda_mult
            p_incident = 1.0 - math.exp(-lambda_eff * (cut_time_eff / 3600.0))

            if self.rng.random() < p_incident:
                self.current_state = "incident"
                downtime = self.rng.expovariate(1.0 / self.op_params["incident_mean"])
                yield self.env.timeout(downtime)
                self.incidents += 1

            # 5. Transfer part downstream
            if self.output_store is not None:
                self.current_state = "blocked"
                yield self.output_store.put(part)
            else:
                self.sink["finished"] += 1


def monitor_system(env, station_workers, buffers, state_log, buffer_log, sample_interval):
    """
    Monitor station state shares and buffer levels over time.
    For each station, state share = fraction of workers in each state.
    """
    while env.now <= SIM_TIME:
        # Machine / station states
        for station, workers in station_workers.items():
            row = {
                "time": env.now,
                "station": station,
            }

            n_workers = len(workers)

            for state in STATE_TYPES:
                row[state] = sum(1 for w in workers if w.current_state == state) / n_workers

            state_log.append(row)

        # Buffer levels
        buffer_row = {"time": env.now}

        for buffer_name, buffer in buffers.items():
            buffer_row[buffer_name] = len(buffer.items)

        buffer_log.append(buffer_row)

        yield env.timeout(sample_interval)


def run_one_replication(
    scenario_name,
    scenario_params,
    capacity_config,
    seed=0,
    sample_interval=SAMPLE_INTERVAL
):
    """
    Run one 8-hour replication of the SimPy production model.

    Parameters
    ----------
    scenario_name:
        Name of material scenario.

    scenario_params:
        Operation-specific multipliers for the scenario.

    capacity_config:
        Dictionary with station capacities, e.g.
        {"OP10": 1, "OP20": 1, "OP30": 1}

    seed:
        Random seed for replication.
    """

    rng = random.Random(seed)
    env = simpy.Environment()

    # Stores
    raw = simpy.Store(env, capacity=100000)
    buffer1 = simpy.Store(env, capacity=BUFFER_CAPACITY)
    buffer2 = simpy.Store(env, capacity=BUFFER_CAPACITY)

    # Initial raw parts
    raw.items.extend(list(range(100000)))

    sink = {"finished": 0}

    station_workers = {
        "OP10": [],
        "OP20": [],
        "OP30": [],
    }

    # OP10
    for j in range(capacity_config["OP10"]):
        station_workers["OP10"].append(
            StationWorker(
                env=env,
                station="OP10",
                worker_id=j + 1,
                input_store=raw,
                output_store=buffer1,
                op_params=OP_PARAMS["OP10"],
                scenario_params=scenario_params["OP10"],
                rng=rng
            )
        )

    # OP20
    for j in range(capacity_config["OP20"]):
        station_workers["OP20"].append(
            StationWorker(
                env=env,
                station="OP20",
                worker_id=j + 1,
                input_store=buffer1,
                output_store=buffer2,
                op_params=OP_PARAMS["OP20"],
                scenario_params=scenario_params["OP20"],
                rng=rng
            )
        )

    # OP30
    for j in range(capacity_config["OP30"]):
        station_workers["OP30"].append(
            StationWorker(
                env=env,
                station="OP30",
                worker_id=j + 1,
                input_store=buffer2,
                output_store=None,
                op_params=OP_PARAMS["OP30"],
                scenario_params=scenario_params["OP30"],
                rng=rng,
                sink=sink
            )
        )

    buffers = {
        "Buffer1": buffer1,
        "Buffer2": buffer2,
    }

    state_log = []
    buffer_log = []

    env.process(
        monitor_system(
            env=env,
            station_workers=station_workers,
            buffers=buffers,
            state_log=state_log,
            buffer_log=buffer_log,
            sample_interval=sample_interval
        )
    )

    env.run(until=SIM_TIME)

    state_df = pd.DataFrame(state_log)
    buffer_df = pd.DataFrame(buffer_log)

    # Summary
    summary = {
        "scenario": scenario_name,
        "seed": seed,
        "finished_parts": sink["finished"],
        "throughput_parts_per_hour": sink["finished"] / (SIM_TIME / 3600.0),
        "OP10_capacity": capacity_config["OP10"],
        "OP20_capacity": capacity_config["OP20"],
        "OP30_capacity": capacity_config["OP30"],
    }

    for station, workers in station_workers.items():
        summary[f"{station}_parts"] = sum(w.parts_processed for w in workers)
        summary[f"{station}_tool_changes"] = sum(w.tool_changes for w in workers)
        summary[f"{station}_incidents"] = sum(w.incidents for w in workers)

    # Active share = busy + tool_change + incident.
    # This is used as a simple dynamic load / bottleneck indicator.
    state_mean_run = state_df.groupby("station")[STATE_TYPES].mean()

    for station in ["OP10", "OP20", "OP30"]:
        active_share = (
            state_mean_run.loc[station, "busy"]
            + state_mean_run.loc[station, "tool_change"]
            + state_mean_run.loc[station, "incident"]
        )

        summary[f"{station}_active_share"] = active_share
        summary[f"{station}_blocked_share"] = state_mean_run.loc[station, "blocked"]
        summary[f"{station}_starved_share"] = state_mean_run.loc[station, "starved"]

    active_dict = {
        station: summary[f"{station}_active_share"]
        for station in ["OP10", "OP20", "OP30"]
    }

    summary["dynamic_bottleneck"] = max(active_dict, key=active_dict.get)

    return summary, state_df, buffer_df


print("Cell 10 completed: SimPy core model functions are ready.")


# In[14]:


# ============================================================
# Cell 11: Case A single-replication test
# ============================================================

test_scenario = "S0_baseline"
test_seed = 1001

test_summary, test_state_df, test_buffer_df = run_one_replication(
    scenario_name=test_scenario,
    scenario_params=SCENARIOS[test_scenario],
    capacity_config=STATION_CAPACITY_CASE_A,
    seed=test_seed,
    sample_interval=SAMPLE_INTERVAL
)

print("Single-replication test completed.")
print("\nSummary:")
for key, value in test_summary.items():
    print(f"{key}: {value}")

print("\nState log head:")
display(test_state_df.head())

print("\nBuffer log head:")
display(test_buffer_df.head())


# In[15]:


# ============================================================
# Cell 12: Case A Monte Carlo test run
# ============================================================

N_REP_CASE_A_TEST = N_REP_TEST

caseA_rows = []
caseA_state_logs = {}
caseA_buffer_logs = {}

for scenario_name in SCENARIO_ORDER:
    for rep in range(N_REP_CASE_A_TEST):
        seed = 10000 + rep

        summary, state_df, buffer_df = run_one_replication(
            scenario_name=scenario_name,
            scenario_params=SCENARIOS[scenario_name],
            capacity_config=STATION_CAPACITY_CASE_A,
            seed=seed,
            sample_interval=SAMPLE_INTERVAL
        )

        summary["configuration"] = "Case_A_configured_bottleneck"
        summary["replication"] = rep
        caseA_rows.append(summary)

        # Keep one representative run for plotting buffer and state trajectories
        if rep == 0:
            caseA_state_logs[scenario_name] = state_df.copy()
            caseA_buffer_logs[scenario_name] = buffer_df.copy()

caseA_results_test = pd.DataFrame(caseA_rows)

caseA_summary_test = (
    caseA_results_test
    .groupby("scenario")
    .agg(
        finished_mean=("finished_parts", "mean"),
        finished_std=("finished_parts", "std"),
        finished_q05=("finished_parts", lambda x: x.quantile(0.05)),
        finished_q95=("finished_parts", lambda x: x.quantile(0.95)),
        throughput_mean=("throughput_parts_per_hour", "mean"),
        throughput_std=("throughput_parts_per_hour", "std"),
        OP10_active_mean=("OP10_active_share", "mean"),
        OP20_active_mean=("OP20_active_share", "mean"),
        OP30_active_mean=("OP30_active_share", "mean"),
        OP10_blocked_mean=("OP10_blocked_share", "mean"),
        OP20_blocked_mean=("OP20_blocked_share", "mean"),
        OP30_tool_changes_mean=("OP30_tool_changes", "mean"),
        OP30_incidents_mean=("OP30_incidents", "mean")
    )
    .reset_index()
)

baseline_finished = caseA_summary_test.loc[
    caseA_summary_test["scenario"] == "S0_baseline",
    "finished_mean"
].iloc[0]

baseline_throughput = caseA_summary_test.loc[
    caseA_summary_test["scenario"] == "S0_baseline",
    "throughput_mean"
].iloc[0]

caseA_summary_test["output_loss_vs_S0_percent"] = (
    (baseline_finished - caseA_summary_test["finished_mean"])
    / baseline_finished * 100
)

caseA_summary_test["throughput_loss_vs_S0_percent"] = (
    (baseline_throughput - caseA_summary_test["throughput_mean"])
    / baseline_throughput * 100
)

caseA_summary_test.round(4)


# In[16]:


# ============================================================
# Cell 13: Case A formal Monte Carlo run
# ============================================================

N_REP_CASE_A = 200

caseA_rows = []
caseA_state_logs = {}
caseA_buffer_logs = {}

for scenario_name in SCENARIO_ORDER:
    for rep in range(N_REP_CASE_A):
        seed = 20000 + rep

        summary, state_df, buffer_df = run_one_replication(
            scenario_name=scenario_name,
            scenario_params=SCENARIOS[scenario_name],
            capacity_config=STATION_CAPACITY_CASE_A,
            seed=seed,
            sample_interval=SAMPLE_INTERVAL
        )

        summary["configuration"] = "Case_A_configured_bottleneck"
        summary["replication"] = rep
        caseA_rows.append(summary)

        # Keep one representative run for buffer / state trajectory plots
        if rep == 0:
            caseA_state_logs[scenario_name] = state_df.copy()
            caseA_buffer_logs[scenario_name] = buffer_df.copy()

caseA_results = pd.DataFrame(caseA_rows)

caseA_summary = (
    caseA_results
    .groupby("scenario")
    .agg(
        finished_mean=("finished_parts", "mean"),
        finished_std=("finished_parts", "std"),
        finished_q05=("finished_parts", lambda x: x.quantile(0.05)),
        finished_q95=("finished_parts", lambda x: x.quantile(0.95)),
        throughput_mean=("throughput_parts_per_hour", "mean"),
        throughput_std=("throughput_parts_per_hour", "std"),

        OP10_active_mean=("OP10_active_share", "mean"),
        OP20_active_mean=("OP20_active_share", "mean"),
        OP30_active_mean=("OP30_active_share", "mean"),

        OP10_blocked_mean=("OP10_blocked_share", "mean"),
        OP20_blocked_mean=("OP20_blocked_share", "mean"),
        OP30_starved_mean=("OP30_starved_share", "mean"),

        OP10_tool_changes_mean=("OP10_tool_changes", "mean"),
        OP20_tool_changes_mean=("OP20_tool_changes", "mean"),
        OP30_tool_changes_mean=("OP30_tool_changes", "mean"),

        OP10_incidents_mean=("OP10_incidents", "mean"),
        OP20_incidents_mean=("OP20_incidents", "mean"),
        OP30_incidents_mean=("OP30_incidents", "mean")
    )
    .reset_index()
)

baseline_finished = caseA_summary.loc[
    caseA_summary["scenario"] == "S0_baseline",
    "finished_mean"
].iloc[0]

baseline_throughput = caseA_summary.loc[
    caseA_summary["scenario"] == "S0_baseline",
    "throughput_mean"
].iloc[0]

caseA_summary["output_loss_vs_S0_percent"] = (
    (baseline_finished - caseA_summary["finished_mean"])
    / baseline_finished * 100
)

caseA_summary["throughput_loss_vs_S0_percent"] = (
    (baseline_throughput - caseA_summary["throughput_mean"])
    / baseline_throughput * 100
)

caseA_summary.round(4)


# In[17]:


# ============================================================
# Cell 14: Case A compact summary table for thesis
# ============================================================

caseA_compact = caseA_summary[
    [
        "scenario",
        "finished_mean",
        "finished_std",
        "finished_q05",
        "finished_q95",
        "throughput_mean",
        "throughput_std",
        "output_loss_vs_S0_percent",
        "OP10_blocked_mean",
        "OP20_blocked_mean",
        "OP30_active_mean",
        "OP30_tool_changes_mean",
        "OP30_incidents_mean"
    ]
].copy()

caseA_compact["scenario"] = caseA_compact["scenario"].map({
    "S0_baseline": "S0 baseline",
    "S1_CE_matrix_drift": "S1 CE/matrix drift",
    "S2_local_heterogeneity": "S2 local heterogeneity",
    "S3_residual_hardening": "S3 residual hardening",
    "S4_combined_adverse": "S4 combined adverse",
})

caseA_compact.round(4)


# In[18]:


# ============================================================
# Cell 15: Common labels and ordering for Case A plots
# ============================================================

scenario_label_map = {
    "S0_baseline": "S0 baseline",
    "S1_CE_matrix_drift": "S1 CE/matrix drift",
    "S2_local_heterogeneity": "S2 local heterogeneity",
    "S3_residual_hardening": "S3 residual hardening",
    "S4_combined_adverse": "S4 combined adverse",
}

scenario_order_raw = [
    "S0_baseline",
    "S1_CE_matrix_drift",
    "S2_local_heterogeneity",
    "S3_residual_hardening",
    "S4_combined_adverse",
]

scenario_order_labels = [scenario_label_map[s] for s in scenario_order_raw]

print("Scenario labels are ready.")


# In[19]:


# ============================================================
# Cell 16: Figure 4.1 - Output distribution under Case A
# ============================================================

plot_df = caseA_results.copy()
plot_df["scenario_label"] = plot_df["scenario"].map(scenario_label_map)

data = [
    plot_df.loc[plot_df["scenario"] == s, "finished_parts"].values
    for s in scenario_order_raw
]

plt.figure(figsize=(9, 5))
plt.boxplot(data, tick_labels=scenario_order_labels, showmeans=True)
plt.ylabel("Finished parts per 8-hour shift")
plt.title("Case A: output distribution under material scenarios")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "caseA_output_distribution.png", dpi=300, bbox_inches="tight")
plt.show()


# In[20]:


# ============================================================
# Cell 17: Figure 4.2 - Machine-state breakdown under Case A
# ============================================================

STATE_TYPES = ["busy", "blocked", "starved", "tool_change", "incident"]

for scenario_name in scenario_order_raw:
    state_df = caseA_state_logs[scenario_name].copy()

    state_mean = (
        state_df.groupby("station")[STATE_TYPES]
        .mean()
        .loc[["OP10", "OP20", "OP30"]]
    )

    plt.figure(figsize=(8.5, 5))

    bottom = np.zeros(len(state_mean))
    x = np.arange(len(state_mean.index))

    for state in STATE_TYPES:
        values = state_mean[state].values
        plt.bar(x, values, bottom=bottom, label=state)
        bottom += values

    plt.xticks(x, state_mean.index)
    plt.ylim(0, 1.0)
    plt.ylabel("Average share of sampled time")
    plt.xlabel("Machine")
    plt.title(f"Case A machine-state breakdown: {scenario_label_map[scenario_name]}")
    plt.legend()
    plt.tight_layout()

    filename = f"caseA_state_breakdown_{scenario_name}.png"
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()


# In[21]:


# ============================================================
# Cell 18: Figure 4.3 - Early buffer filling behaviour under Case A
# ============================================================

for scenario_name in scenario_order_raw:
    buffer_df = caseA_buffer_logs[scenario_name].copy()

    # Focus on the early filling period: first 20 minutes
    early_df = buffer_df[buffer_df["time"] <= 20 * 60].copy()
    early_df["time_min"] = early_df["time"] / 60.0

    plt.figure(figsize=(8.5, 4.8))
    plt.plot(early_df["time_min"], early_df["Buffer1"], label="Buffer1")
    plt.plot(early_df["time_min"], early_df["Buffer2"], label="Buffer2")

    plt.xlabel("Time (minutes)")
    plt.ylabel("Buffer level (parts)")
    plt.title(f"Case A early buffer filling: {scenario_label_map[scenario_name]}")
    plt.legend()
    plt.tight_layout()

    filename = f"caseA_buffer_filling_{scenario_name}.png"
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()


# In[22]:


# ============================================================
# Cell 19: Figure 4.4 - OP30 event burden under Case A
# ============================================================

event_df = caseA_summary.copy()
event_df["scenario_label"] = event_df["scenario"].map(scenario_label_map)
event_df = event_df.set_index("scenario").loc[scenario_order_raw].reset_index()

x = np.arange(len(event_df))
width = 0.35

plt.figure(figsize=(9, 5))
plt.bar(x - width/2, event_df["OP30_tool_changes_mean"], width=width, label="OP30 tool changes mean")
plt.bar(x + width/2, event_df["OP30_incidents_mean"], width=width, label="OP30 incidents mean")

plt.xticks(x, event_df["scenario_label"], rotation=15)
plt.ylabel("Mean number of events per 8-hour shift")
plt.title("Case A: OP30 event burden under material scenarios")
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "caseA_OP30_event_burden.png", dpi=300, bbox_inches="tight")
plt.show()

event_df[["scenario_label", "OP30_tool_changes_mean", "OP30_incidents_mean"]].round(4)


# In[23]:


# ============================================================
# Export Case A compact table to Excel
# ============================================================

caseA_output_path = OUTPUT_DIR / "caseA_results.xlsx"

with pd.ExcelWriter(caseA_output_path) as writer:
    caseA_compact.round(4).to_excel(
        writer,
        sheet_name="CaseA_compact_summary",
        index=False
    )

    caseA_summary.round(4).to_excel(
        writer,
        sheet_name="CaseA_full_summary",
        index=False
    )

    caseA_results.round(4).to_excel(
        writer,
        sheet_name="CaseA_replications",
        index=False
    )

print(f"Saved Case A results to: {caseA_output_path}")


# In[ ]:




