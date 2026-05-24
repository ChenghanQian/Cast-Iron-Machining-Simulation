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


print(type(SCENARIOS))
print(list(SCENARIOS.keys()))
print(SCENARIO_ORDER)
print(OP_PARAMS["OP30"])


# In[14]:


# ============================================================
# Cell A1: New imports and constants for v_ratio sweep
# ============================================================
import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import simpy
from pathlib import Path
from copy import deepcopy

# Reuse OUTPUT_DIR from your earlier cells if it exists.
# Otherwise create a new one for the v_ratio sweep results.
try:
    OUTPUT_DIR
except NameError:
    OUTPUT_DIR = Path("thesis_sim_outputs")
    OUTPUT_DIR.mkdir(exist_ok=True)

VRATIO_OUTPUT_DIR = OUTPUT_DIR / "vratio_sweep"
VRATIO_OUTPUT_DIR.mkdir(exist_ok=True)

# Taylor exponent for grey cast iron + carbide tooling.
# Documented in thesis: literature range 0.20-0.30, default 0.25.
TAYLOR_N = 0.25

# v_ratio sweep range. Step 0.05 = 13 points.
# Range slightly wider than realistic industrial adjustment (~+/-20%)
# to ensure optima fall inside the swept range.
VRATIO_LIST = [round(0.70 + 0.05 * i, 3) for i in range(13)]

# Monte Carlo replications per (scenario, v_ratio) pair.
# Day-1 budget: 50 reps. Increase to 100-200 later for final figures.
N_REPS_SWEEP = 200

print("Cell A1 done.")
print(f"VRATIO_LIST: {VRATIO_LIST}")
print(f"N_REPS_SWEEP per (scenario, v_ratio): {N_REPS_SWEEP}")
print(f"Total simulations to run: {5 * len(VRATIO_LIST) * N_REPS_SWEEP}")


# In[15]:


# ============================================================
# Cell A3: Taylor module - OP30 cut_time and tool_life as functions of v_ratio
# ============================================================
# Physics:
# - cut_time(v_c) = cut_time_base / v_ratio
#       (cutting time is inversely proportional to cutting speed,
#       assuming fixed material volume per part)
# - Taylor: V * T^n = C_T  =>  T(v_c) = T_base * v_ratio^(-1/n)
#       (tool life decays much faster than cut_time grows)
#
# Material effect (via k_wear) is applied on top: T_eff = T_nom(v_ratio) / k_wear

OP30_BASELINE_TAYLOR = {
    "cut_time_base": 528.00,
    "tool_life_base": 1439.00,
    "tool_change_time": 500,
    "setup_alloc": 9.00,
    "aux_time": 0.00,
    "lambda0": 0.083,
    "incident_mean": 300,
}


def op30_params_at_vratio(v_ratio, baseline=OP30_BASELINE_TAYLOR, n=TAYLOR_N):
    """
    Return an OP30 op_params dict with cut_time and tool_life updated for v_ratio.
    Other fields are inherited from baseline unchanged.

    At v_ratio = 1.0 this returns exactly the original OP30 baseline.
    """
    if v_ratio <= 0:
        raise ValueError("v_ratio must be positive")
    return {
        "cut_time": baseline["cut_time_base"] / v_ratio,
        "tool_life": baseline["tool_life_base"] * (v_ratio ** (-1.0 / n)),
        "tool_change_time": baseline["tool_change_time"],
        "setup_alloc": baseline["setup_alloc"],
        "aux_time": baseline["aux_time"],
        "lambda0": baseline["lambda0"],
        "incident_mean": baseline["incident_mean"],
    }


# Sanity check: identity at v_ratio = 1.0
_check = op30_params_at_vratio(1.0)
assert abs(_check["cut_time"] - 528.00) < 1e-9, "Identity check failed: cut_time"
assert abs(_check["tool_life"] - 1439.00) < 1e-9, "Identity check failed: tool_life"
print("Cell A3 done. Identity check passed.")

# Quick sweep table for thesis appendix
_sweep_rows = []
for vr in VRATIO_LIST:
    p = op30_params_at_vratio(vr)
    _sweep_rows.append({
        "v_ratio": vr,
        "cut_time_s": round(p["cut_time"], 2),
        "tool_life_s": round(p["tool_life"], 1),
        "parts_per_tool_nom": round(p["tool_life"] / p["cut_time"], 2),
    })
taylor_sweep_df = pd.DataFrame(_sweep_rows)
print(taylor_sweep_df.to_string(index=False))


# In[16]:


# ============================================================
# Cell A4: SimPy model adapted for v_ratio sweep
# ============================================================
# This replicates your existing StationWorker logic exactly.
# Only the OP30 op_params are now passed in dynamically (per v_ratio),
# instead of being read from a global OP_PARAMS["OP30"].
#
# All other operations (OP10, OP20) and all scenario logic (k_time, k_wear,
# lambda_mult) remain identical to your original model.

# Simulation settings (kept identical to your Cell 9)
SIM_TIME_SWEEP = 8 * 3600
BUFFER_CAPACITY_SWEEP = 10
SAMPLE_INTERVAL_SWEEP = 30
STATE_TYPES_SWEEP = ["busy", "blocked", "starved", "tool_change", "incident"]


class StationWorkerSweep:
    """Identical to your StationWorker. Renamed only to avoid namespace clashes."""

    def __init__(self, env, station, worker_id, input_store, output_store,
                 op_params, scenario_params, rng, sink=None):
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
            self.current_state = "starved"
            part = yield self.input_store.get()

            self.current_state = "busy"

            ktime = self.scenario_params["ktime"]
            kwear = self.scenario_params["kwear"]
            lambda_mult = self.scenario_params["lambda_mult"]

            cut_time_nom = self.op_params["cut_time"]
            aux_time_nom = self.op_params["aux_time"]
            setup_alloc = self.op_params["setup_alloc"]

            cut_time_eff = cut_time_nom * ktime
            aux_time_eff = aux_time_nom * ktime
            noise = self.rng.triangular(0.98, 1.00, 1.02)
            processing_time = (cut_time_eff + aux_time_eff) * noise + setup_alloc

            yield self.env.timeout(processing_time)
            self.parts_processed += 1

            self.tool_consumed += cut_time_eff * kwear

            if self.tool_consumed >= self.op_params["tool_life"]:
                self.current_state = "tool_change"
                yield self.env.timeout(self.op_params["tool_change_time"])
                self.tool_changes += 1
                self.tool_consumed = self.tool_consumed - self.op_params["tool_life"]

            lambda_eff = self.op_params["lambda0"] * lambda_mult
            p_incident = 1.0 - math.exp(-lambda_eff * (cut_time_eff / 3600.0))
            if self.rng.random() < p_incident:
                self.current_state = "incident"
                downtime = self.rng.expovariate(1.0 / self.op_params["incident_mean"])
                yield self.env.timeout(downtime)
                self.incidents += 1

            if self.output_store is not None:
                self.current_state = "blocked"
                yield self.output_store.put(part)
            else:
                self.sink["finished"] += 1


def run_one_replication_sweep(scenario_name, scenario_params, op30_params, seed=0):
    """
    Run a single 8-hour replication for one (scenario, v_ratio) combination.

    scenario_params : dict like SCENARIOS[scenario_name]
        Contains per-operation multipliers {ktime, kwear, lambda_mult}.
    op30_params : dict
        OP30 operation parameters computed from op30_params_at_vratio(v_ratio).
    """
    rng = random.Random(seed)
    env = simpy.Environment()

    raw = simpy.Store(env, capacity=100000)
    buffer1 = simpy.Store(env, capacity=BUFFER_CAPACITY_SWEEP)
    buffer2 = simpy.Store(env, capacity=BUFFER_CAPACITY_SWEEP)
    raw.items.extend(list(range(100000)))
    sink = {"finished": 0}

    workers = {"OP10": [], "OP20": [], "OP30": []}

    workers["OP10"].append(StationWorkerSweep(
        env, "OP10", 1, raw, buffer1,
        OP_PARAMS["OP10"], scenario_params["OP10"], rng))
    workers["OP20"].append(StationWorkerSweep(
        env, "OP20", 1, buffer1, buffer2,
        OP_PARAMS["OP20"], scenario_params["OP20"], rng))
    workers["OP30"].append(StationWorkerSweep(
        env, "OP30", 1, buffer2, None,
        op30_params, scenario_params["OP30"], rng, sink=sink))

    env.run(until=SIM_TIME_SWEEP)

    return {
        "scenario": scenario_name,
        "seed": seed,
        "finished": sink["finished"],
        "OP30_tool_changes": workers["OP30"][0].tool_changes,
        "OP30_incidents": workers["OP30"][0].incidents,
        "OP30_parts": workers["OP30"][0].parts_processed,
        "OP10_parts": workers["OP10"][0].parts_processed,
        "OP20_parts": workers["OP20"][0].parts_processed,
    }


# Quick validation: v_ratio=1.0 + S0 should reproduce your Case A baseline (~39.7)
print("Cell A4 done. Running validation: S0 baseline at v_ratio=1.0, 20 reps...")
_validation_rows = []
_op30_validate = op30_params_at_vratio(1.0)
for rep in range(20):
    _r = run_one_replication_sweep(
        scenario_name="S0_baseline",
        scenario_params=SCENARIOS["S0_baseline"],
        op30_params=_op30_validate,
        seed=20000 + rep,
    )
    _validation_rows.append(_r)
_val_df = pd.DataFrame(_validation_rows)
print(f"  Validation finished_mean: {_val_df['finished'].mean():.2f} "
      f"(target ~39.7 from Case A)")
print(f"  Validation OP30_tool_changes_mean: {_val_df['OP30_tool_changes'].mean():.2f} "
      f"(target ~13.96 from Case A)")


# In[17]:


# ============================================================
# Cell A5: Full v_ratio sweep across all material scenarios
# ============================================================
# Total simulations = 5 scenarios x len(VRATIO_LIST) x N_REPS_SWEEP
# With defaults (5 x 13 x 50 = 3250), expect ~30-90 minutes depending on machine.
#
# Tip: while this runs, you can continue working on cost layer / thesis writing
# in a separate notebook or window.

import time

sweep_rows = []
_t_start = time.time()
_total_pairs = len(SCENARIO_ORDER) * len(VRATIO_LIST)
_pair_idx = 0

for scenario_name in SCENARIO_ORDER:
    for v_ratio in VRATIO_LIST:
        _pair_idx += 1
        _t_pair_start = time.time()

        op30_params = op30_params_at_vratio(v_ratio)

        for rep in range(N_REPS_SWEEP):
            seed = 30000 + rep + int(v_ratio * 10000)
            r = run_one_replication_sweep(
                scenario_name=scenario_name,
                scenario_params=SCENARIOS[scenario_name],
                op30_params=op30_params,
                seed=seed,
            )
            r["v_ratio"] = v_ratio
            r["replication"] = rep
            sweep_rows.append(r)

        _elapsed = time.time() - _t_pair_start
        _total_elapsed = time.time() - _t_start
        _eta = _total_elapsed / _pair_idx * (_total_pairs - _pair_idx)
        print(f"[{_pair_idx}/{_total_pairs}] {scenario_name} v_ratio={v_ratio} "
              f"done in {_elapsed:.1f}s. Total elapsed {_total_elapsed/60:.1f}min, "
              f"ETA {_eta/60:.1f}min")

sweep_df = pd.DataFrame(sweep_rows)
print(f"\nSweep complete. Total simulations: {len(sweep_df)}")
print(f"Total time: {(time.time() - _t_start)/60:.1f} minutes")

# Save raw results
sweep_df.to_csv(VRATIO_OUTPUT_DIR / "sweep_raw_replications.csv", index=False)
print(f"Saved raw replications to {VRATIO_OUTPUT_DIR / 'sweep_raw_replications.csv'}")


# In[22]:


# ============================================================
# Cell A5-reload: Load previously saved sweep results from disk
# ============================================================
# Use this INSTEAD of Cell A5 if you've already run the sweep before
# and just want to continue from saved CSV without re-simulating.

sweep_df = pd.read_csv(VRATIO_OUTPUT_DIR / "sweep_raw_replications.csv")
print(f"Loaded sweep_df from disk: {len(sweep_df)} rows")
print(f"Scenarios: {sorted(sweep_df['scenario'].unique())}")
print(f"v_ratios:  {sorted(sweep_df['v_ratio'].unique())}")
print(f"Reps per pair: {sweep_df.groupby(['scenario','v_ratio']).size().iloc[0]}")


# In[18]:


# ============================================================
# Cell A6: Aggregate sweep results, find optima, plot Figure A
# ============================================================

# Aggregate per (scenario, v_ratio)
sweep_summary = (
    sweep_df
    .groupby(["scenario", "v_ratio"])
    .agg(
        finished_mean=("finished", "mean"),
        finished_std=("finished", "std"),
        finished_q05=("finished", lambda x: x.quantile(0.05)),
        finished_q95=("finished", lambda x: x.quantile(0.95)),
        OP30_tool_changes_mean=("OP30_tool_changes", "mean"),
        OP30_incidents_mean=("OP30_incidents", "mean"),
    )
    .reset_index()
)
sweep_summary["throughput_per_hour"] = sweep_summary["finished_mean"] / 8.0

# Find optimum v_ratio per scenario
optima_rows = []
for scenario_name in SCENARIO_ORDER:
    sub = sweep_summary[sweep_summary["scenario"] == scenario_name]
    idx_best = sub["finished_mean"].idxmax()
    best = sub.loc[idx_best]
    optima_rows.append({
        "scenario": scenario_name,
        "optimal_v_ratio": best["v_ratio"],
        "optimal_finished_mean": best["finished_mean"],
        "finished_at_vratio_1.0": sub.loc[
            sub["v_ratio"] == 1.0, "finished_mean"
        ].values[0] if 1.0 in sub["v_ratio"].values else None,
    })
optima_df = pd.DataFrame(optima_rows)

# Compute "unavoidable loss" relative to S0 optimum
s0_optimum = optima_df.loc[
    optima_df["scenario"] == "S0_baseline", "optimal_finished_mean"
].values[0]
optima_df["unavoidable_loss_vs_S0_pct"] = (
    100 * (s0_optimum - optima_df["optimal_finished_mean"]) / s0_optimum
)

print("=" * 60)
print("OPTIMA TABLE - this is the key result")
print("=" * 60)
print(optima_df.round(3).to_string(index=False))

# Save
sweep_summary.to_csv(VRATIO_OUTPUT_DIR / "sweep_summary.csv", index=False)
optima_df.to_csv(VRATIO_OUTPUT_DIR / "optima.csv", index=False)

# ============================================================
# Figure A: production rate vs v_ratio, 5 scenarios
# ============================================================
scenario_label_map = {
    "S0_baseline": "S0 baseline",
    "S1_CE_matrix_drift": "S1 CE/matrix drift",
    "S2_local_heterogeneity": "S2 local heterogeneity",
    "S3_residual_hardening": "S3 residual hardening",
    "S4_combined_adverse": "S4 combined adverse",
}

plt.figure(figsize=(10, 6))
for scenario_name in SCENARIO_ORDER:
    sub = sweep_summary[sweep_summary["scenario"] == scenario_name].sort_values("v_ratio")
    plt.plot(sub["v_ratio"], sub["finished_mean"],
             marker="o", label=scenario_label_map[scenario_name])
    # Mark optimum
    opt = optima_df[optima_df["scenario"] == scenario_name].iloc[0]
    plt.scatter([opt["optimal_v_ratio"]], [opt["optimal_finished_mean"]],
                marker="*", s=200, edgecolor="black", linewidth=1.2, zorder=5)

plt.axvline(x=1.0, color="gray", linestyle=":", alpha=0.6,
            label="Original baseline v_ratio = 1.0")
plt.xlabel("Normalized cutting speed v_ratio (v_c / v_baseline)")
plt.ylabel("Finished parts per 8-hour shift (mean)")
plt.title("Figure A: Production rate vs cutting speed under material scenarios\n"
          "(stars mark per-scenario optima)")
plt.legend(loc="best", framealpha=0.9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(VRATIO_OUTPUT_DIR / "figureA_production_vs_vratio.png",
            dpi=300, bbox_inches="tight")
plt.show()

print(f"\nFigure A saved to {VRATIO_OUTPUT_DIR / 'figureA_production_vs_vratio.png'}")
print(f"Summary saved to {VRATIO_OUTPUT_DIR / 'sweep_summary.csv'}")
print(f"Optima saved to {VRATIO_OUTPUT_DIR / 'optima.csv'}")


# In[19]:


# check parameter
for scenario in ["S3_residual_hardening", "S4_combined_adverse"]:
    print(f"{scenario}:")
    for op in ["OP10", "OP20", "OP30"]:
        params = SCENARIOS[scenario][op]
        print(f"  {op}: ktime={params['ktime']:.4f}, kwear={params['kwear']:.4f}, "
              f"lambda_mult={params['lambda_mult']:.4f}")


# In[20]:


# save
import shutil
src = VRATIO_OUTPUT_DIR / "sweep_summary.csv"
shutil.copy(src, VRATIO_OUTPUT_DIR / "sweep_summary_50reps.csv")

src2 = VRATIO_OUTPUT_DIR / "optima.csv"
shutil.copy(src2, VRATIO_OUTPUT_DIR / "optima_50reps.csv")

src3 = VRATIO_OUTPUT_DIR / "figureA_production_vs_vratio.png"
shutil.copy(src3, VRATIO_OUTPUT_DIR / "figureA_50reps.png")

print("Backed up 50-rep results.")


# In[21]:


# ============================================================
# Cell A7: Cost layer
# ============================================================
# Converts simulation outputs (finished parts, tool changes, incidents)
# into unit-cost numbers per (scenario, v_ratio).
#
# Cost model:
#   C_machine = sum over stations of (active_hours * machine_rate)
#   C_tool    = sum over stations of (tool_changes * cost_per_change)
#   C_scrap   = incidents * scrap_rate * (raw + accumulated processing cost)
#   C_raw     = raw casting cost per finished part
#   Unit cost = (C_machine + C_tool + C_scrap + C_raw * finished) / finished
#
# Sources (to be documented in thesis):
#   - Tool prices: Seco Suggest, accessed 2026-01-20
#   - Machine rates: commercial European CNC service rates,
#     EngMotion 2024, AT-Machining, Elimold 2026
#   - Grey iron raw price: ChemAnalyst Q4 2025 (~3 USD/kg)
#   - Drill regrind: New England Tooling, Mactech (3-5 regrinds, 60% effective life)
#   - Scrap conversion: assumed 30%, sensitivity 10%/50%

# ------------------------------------------------------------
# Cost parameters
# ------------------------------------------------------------
COST_PARAMS = {
    # Machine hour rates, EUR/h
    "machine_rate_OP10": 65.0,
    "machine_rate_OP20": 65.0,
    "machine_rate_OP30": 100.0,

    # Tool cost per change event, EUR
    "tool_cost_OP10": 134.0,   # face mill: 8-insert set, half-set effective per change
    "tool_cost_OP20":  77.0,   # solid drill 216 EUR, regrindable 3x @ 60% effective life
    "tool_cost_OP30":  15.0,   # turning insert: 29.2 EUR with edge-index averaging

    # Raw material per part (grey cast iron casting, 5 kg @ ~6 EUR/kg)
    "raw_cost_per_part": 30.0,

    # Quality loss: incident -> scrap conversion
    "scrap_conversion_rate": 0.30,

    # Shift length, hours (must match SIM_TIME)
    "shift_hours": 8.0,
}

# Sanity check: shift_hours matches simulation time
assert abs(COST_PARAMS["shift_hours"] * 3600 - SIM_TIME_SWEEP) < 1.0, \
    "shift_hours mismatch with SIM_TIME_SWEEP"


# ------------------------------------------------------------
# Per-replication cost calculation
# ------------------------------------------------------------
def compute_costs_for_replication(row, cost_params=COST_PARAMS):
    """
    Compute cost components for a single replication row from sweep_df.

    Assumptions:
    - Active hours per station are approximated from parts_processed and
      nominal cycle time. This avoids needing state-share logs in the
      lightweight sweep. For OP10/OP20 (small cycles, rarely the bottleneck)
      we use parts * nominal_cycle / 3600. For OP30 (the bottleneck) we
      attribute the full shift to it (its active_share is ~1.0 in Case A).
    - Scrap cost = incidents * scrap_rate * (raw + average accumulated cost).
      We approximate "accumulated cost up to OP30 incident" by counting raw
      + the average OP10 and OP20 share. Simplified but defensible.
    """
    finished = row["finished"]
    if finished <= 0:
        return None

    shift_hours = cost_params["shift_hours"]

    # Machine cost
    # OP30 active for full shift (it is the bottleneck in this configuration)
    c_machine_OP30 = shift_hours * cost_params["machine_rate_OP30"]

    # OP10 and OP20 active hours: parts_processed * nominal cycle / 3600
    op10_cycle = OP_PARAMS["OP10"]["cut_time"] + OP_PARAMS["OP10"]["aux_time"] + \
                 OP_PARAMS["OP10"]["setup_alloc"]
    op20_cycle = OP_PARAMS["OP20"]["cut_time"] + OP_PARAMS["OP20"]["aux_time"] + \
                 OP_PARAMS["OP20"]["setup_alloc"]
    op10_active_h = row["OP10_parts"] * op10_cycle / 3600.0
    op20_active_h = row["OP20_parts"] * op20_cycle / 3600.0
    # Bound by shift length
    op10_active_h = min(op10_active_h, shift_hours)
    op20_active_h = min(op20_active_h, shift_hours)
    # Idle time (blocked/starved) still costs the machine, so charge full shift.
    # This is the standard fully-allocated machine cost convention.
    c_machine_OP10 = shift_hours * cost_params["machine_rate_OP10"]
    c_machine_OP20 = shift_hours * cost_params["machine_rate_OP20"]

    c_machine_total = c_machine_OP10 + c_machine_OP20 + c_machine_OP30

    # Tool cost
    c_tool_OP10 = row.get("OP10_tool_changes", 0) * cost_params["tool_cost_OP10"]
    c_tool_OP20 = row.get("OP20_tool_changes", 0) * cost_params["tool_cost_OP20"]
    c_tool_OP30 = row["OP30_tool_changes"] * cost_params["tool_cost_OP30"]
    c_tool_total = c_tool_OP10 + c_tool_OP20 + c_tool_OP30

    # Raw material cost (for finished parts produced)
    c_raw = finished * cost_params["raw_cost_per_part"]

    # Scrap cost
    # Each OP30 incident has a probability of producing a scrapped part.
    # Assume scrap loss per scrapped part = raw + average OP10/OP20 processing cost
    # absorbed before the OP30 incident.
    op10_unit_cost = (op10_cycle / 3600.0) * cost_params["machine_rate_OP10"]
    op20_unit_cost = (op20_cycle / 3600.0) * cost_params["machine_rate_OP20"]
    op30_cycle_partial = OP_PARAMS["OP30"]["cut_time"] / 2.0  # mid-process avg
    op30_unit_cost_partial = (op30_cycle_partial / 3600.0) * cost_params["machine_rate_OP30"]

    scrap_loss_per_event = (
        cost_params["raw_cost_per_part"]
        + op10_unit_cost + op20_unit_cost + op30_unit_cost_partial
    )

    n_scrap = row["OP30_incidents"] * cost_params["scrap_conversion_rate"]
    c_scrap = n_scrap * scrap_loss_per_event

    # Total
    c_total = c_machine_total + c_tool_total + c_raw + c_scrap

    # Unit cost per finished part
    unit_cost = c_total / finished

    return {
        "c_machine": c_machine_total,
        "c_tool": c_tool_total,
        "c_raw": c_raw,
        "c_scrap": c_scrap,
        "c_total": c_total,
        "unit_cost": unit_cost,
        "n_scrap_expected": n_scrap,
        # Component breakdown per unit
        "uc_machine": c_machine_total / finished,
        "uc_tool": c_tool_total / finished,
        "uc_raw": cost_params["raw_cost_per_part"],
        "uc_scrap": c_scrap / finished,
    }


# ------------------------------------------------------------
# Apply to entire sweep
# ------------------------------------------------------------
cost_rows = []
for _, row in sweep_df.iterrows():
    cost = compute_costs_for_replication(row)
    if cost is None:
        continue
    combined = {
        "scenario": row["scenario"],
        "v_ratio": row["v_ratio"],
        "replication": row["replication"],
        "finished": row["finished"],
        **cost,
    }
    cost_rows.append(combined)

cost_df = pd.DataFrame(cost_rows)

print(f"Cost computation done: {len(cost_df)} rows")
print()

# ------------------------------------------------------------
# Aggregate per (scenario, v_ratio)
# ------------------------------------------------------------
cost_summary = (
    cost_df
    .groupby(["scenario", "v_ratio"])
    .agg(
        unit_cost_mean=("unit_cost", "mean"),
        unit_cost_std=("unit_cost", "std"),
        finished_mean=("finished", "mean"),
        uc_machine_mean=("uc_machine", "mean"),
        uc_tool_mean=("uc_tool", "mean"),
        uc_raw_mean=("uc_raw", "mean"),
        uc_scrap_mean=("uc_scrap", "mean"),
    )
    .reset_index()
)

# Find per-scenario MINIMUM unit cost (i.e. optimal v_ratio under cost objective)
cost_optima_rows = []
for scenario_name in SCENARIO_ORDER:
    sub = cost_summary[cost_summary["scenario"] == scenario_name]
    idx_best = sub["unit_cost_mean"].idxmin()
    best = sub.loc[idx_best]
    cost_optima_rows.append({
        "scenario": scenario_name,
        "cost_optimal_v_ratio": best["v_ratio"],
        "cost_optimal_unit_cost": best["unit_cost_mean"],
        "cost_optimal_finished": best["finished_mean"],
        "uc_machine_at_opt": best["uc_machine_mean"],
        "uc_tool_at_opt": best["uc_tool_mean"],
        "uc_scrap_at_opt": best["uc_scrap_mean"],
    })
cost_optima_df = pd.DataFrame(cost_optima_rows)

# Reference: S0 baseline minimum cost
s0_min_cost = cost_optima_df.loc[
    cost_optima_df["scenario"] == "S0_baseline", "cost_optimal_unit_cost"
].values[0]

cost_optima_df["unavoidable_cost_increase_vs_S0_pct"] = (
    100.0 * (cost_optima_df["cost_optimal_unit_cost"] - s0_min_cost) / s0_min_cost
)

print("=" * 75)
print("COST OPTIMA - the headline numbers")
print("=" * 75)
print(cost_optima_df.round(3).to_string(index=False))

# Save
cost_df.to_csv(VRATIO_OUTPUT_DIR / "cost_raw_replications.csv", index=False)
cost_summary.to_csv(VRATIO_OUTPUT_DIR / "cost_summary.csv", index=False)
cost_optima_df.to_csv(VRATIO_OUTPUT_DIR / "cost_optima.csv", index=False)
print(f"\nCost CSVs saved to {VRATIO_OUTPUT_DIR}")


# In[23]:


# ============================================================
# Cell A8: Cost-axis figures
# ============================================================

scenario_label_map = {
    "S0_baseline": "S0 baseline",
    "S1_CE_matrix_drift": "S1 CE/matrix drift",
    "S2_local_heterogeneity": "S2 local heterogeneity",
    "S3_residual_hardening": "S3 residual hardening",
    "S4_combined_adverse": "S4 combined adverse",
}

# ------------------------------------------------------------
# Figure B: unit cost vs v_ratio (U-shaped curves)
# ------------------------------------------------------------
plt.figure(figsize=(10, 6))
for scenario_name in SCENARIO_ORDER:
    sub = cost_summary[cost_summary["scenario"] == scenario_name].sort_values("v_ratio")
    plt.plot(sub["v_ratio"], sub["unit_cost_mean"],
             marker="o", label=scenario_label_map[scenario_name])
    # Mark cost-optimal point
    opt = cost_optima_df[cost_optima_df["scenario"] == scenario_name].iloc[0]
    plt.scatter([opt["cost_optimal_v_ratio"]], [opt["cost_optimal_unit_cost"]],
                marker="*", s=240, edgecolor="black", linewidth=1.2, zorder=5)

plt.axvline(x=1.0, color="gray", linestyle=":", alpha=0.6,
            label="Original baseline v_ratio = 1.0")
plt.xlabel("Normalized cutting speed v_ratio (v_c / v_baseline)")
plt.ylabel("Unit cost per finished part (EUR, mean)")
plt.title("Figure B: Unit cost vs cutting speed under material scenarios\n"
          "(stars mark per-scenario cost-optimal v_ratio)")
plt.legend(loc="best", framealpha=0.9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(VRATIO_OUTPUT_DIR / "figureB_unitcost_vs_vratio.png",
            dpi=300, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Figure C: per-scenario cost-optimal comparison
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: minimum achievable unit cost per scenario
ax = axes[0]
scenarios_short = [scenario_label_map[s] for s in SCENARIO_ORDER]
costs_min = [cost_optima_df.loc[cost_optima_df["scenario"] == s,
                                "cost_optimal_unit_cost"].values[0]
             for s in SCENARIO_ORDER]
bars = ax.bar(scenarios_short, costs_min,
              color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
ax.set_ylabel("Cost-optimal unit cost (EUR/part)")
ax.set_title("Per-scenario minimum achievable unit cost\n"
             "(at each scenario's own optimal v_ratio)")
ax.tick_params(axis="x", rotation=15)
# Label bars with cost
for bar, cost in zip(bars, costs_min):
    ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.5,
            f"€{cost:.2f}", ha="center", va="bottom", fontsize=9)
ax.grid(True, alpha=0.3, axis="y")

# Right: unavoidable cost increase relative to S0
ax = axes[1]
loss_pct = [cost_optima_df.loc[cost_optima_df["scenario"] == s,
                               "unavoidable_cost_increase_vs_S0_pct"].values[0]
            for s in SCENARIO_ORDER]
bars = ax.bar(scenarios_short, loss_pct,
              color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
ax.set_ylabel("Unavoidable cost increase vs S0 (%)")
ax.set_title("Unavoidable cost penalty of material variability\n"
             "(after per-scenario v_ratio optimization)")
ax.tick_params(axis="x", rotation=15)
for bar, pct in zip(bars, loss_pct):
    ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.1,
            f"{pct:.2f}%", ha="center", va="bottom", fontsize=9)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(VRATIO_OUTPUT_DIR / "figureC_cost_optimal_comparison.png",
            dpi=300, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Figure D: cost component decomposition (stacked bar at each scenario's optimum)
# ------------------------------------------------------------
plt.figure(figsize=(11, 6))
component_data = {
    "Machine": [cost_optima_df.loc[cost_optima_df["scenario"] == s,
                                   "uc_machine_at_opt"].values[0]
                for s in SCENARIO_ORDER],
    "Tool":    [cost_optima_df.loc[cost_optima_df["scenario"] == s,
                                   "uc_tool_at_opt"].values[0]
                for s in SCENARIO_ORDER],
    "Raw":     [COST_PARAMS["raw_cost_per_part"]] * 5,
    "Scrap":   [cost_optima_df.loc[cost_optima_df["scenario"] == s,
                                   "uc_scrap_at_opt"].values[0]
                for s in SCENARIO_ORDER],
}
bottom = np.zeros(5)
x = np.arange(5)
colors = {"Machine": "#4C72B0", "Tool": "#DD8452", "Raw": "#55A868", "Scrap": "#C44E52"}
for component, values in component_data.items():
    plt.bar(x, values, bottom=bottom, label=component, color=colors[component])
    bottom += np.array(values)
plt.xticks(x, scenarios_short, rotation=15)
plt.ylabel("Unit cost per finished part (EUR)")
plt.title("Figure D: Unit cost decomposition at per-scenario cost optimum")
plt.legend()
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(VRATIO_OUTPUT_DIR / "figureD_cost_decomposition.png",
            dpi=300, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------
# Headline summary
# ------------------------------------------------------------
print("=" * 75)
print("HEADLINE NUMBERS FOR ABSTRACT / DEFENSE")
print("=" * 75)
print(f"S0 baseline minimum unit cost: €{s0_min_cost:.2f}/part "
      f"at v_ratio = {cost_optima_df.loc[0, 'cost_optimal_v_ratio']}")
print()
print("Unavoidable cost penalty from material variability "
      "(after process re-optimization):")
for _, row in cost_optima_df.iterrows():
    print(f"  {scenario_label_map[row['scenario']]:30s}: "
          f"€{row['cost_optimal_unit_cost']:.2f}/part  "
          f"(+{row['unavoidable_cost_increase_vs_S0_pct']:+.2f}% vs S0, "
          f"at v_ratio = {row['cost_optimal_v_ratio']})")
print()
print("=> The unavoidable cost penalty is the upper bound on what "
      "incoming-material quality improvement can be worth per part.")


# In[24]:


# ============================================================
# Cell A9: Cost sensitivity analysis
# ============================================================
# Question: how does the headline result (S3 ~+10% unavoidable penalty)
# change if cost parameters shift?
#
# We sweep three parameters around their baseline:
#   - scrap_conversion_rate: 0.10, 0.30, 0.50
#   - raw_cost_per_part:     20, 30, 40  EUR
#   - tool_cost_OP30:        10, 15, 30  EUR  (and proportionally OP10/20)
#
# For each combination we recompute unit costs and re-find each scenario's
# cost-optimal v_ratio, then report S3's unavoidable cost increase vs S0.

from itertools import product

sensitivity_results = []

scrap_rates    = [0.10, 0.30, 0.50]
raw_costs      = [20.0, 30.0, 40.0]
tool_op30_costs = [10.0, 15.0, 30.0]

for scrap_r, raw_c, tool_c in product(scrap_rates, raw_costs, tool_op30_costs):
    # Build modified cost params
    cp_mod = COST_PARAMS.copy()
    cp_mod["scrap_conversion_rate"] = scrap_r
    cp_mod["raw_cost_per_part"] = raw_c
    cp_mod["tool_cost_OP30"] = tool_c
    # Scale OP10/OP20 tool costs proportionally to OP30 change
    op30_scale = tool_c / 15.0
    cp_mod["tool_cost_OP10"] = 134.0 * op30_scale
    cp_mod["tool_cost_OP20"] = 77.0 * op30_scale

    # Recompute costs for all replications
    local_rows = []
    for _, row in sweep_df.iterrows():
        cost = compute_costs_for_replication(row, cost_params=cp_mod)
        if cost is None:
            continue
        local_rows.append({
            "scenario": row["scenario"],
            "v_ratio": row["v_ratio"],
            "unit_cost": cost["unit_cost"],
        })
    local_df = pd.DataFrame(local_rows)

    # Aggregate and find optima
    local_agg = local_df.groupby(["scenario", "v_ratio"])["unit_cost"].mean().reset_index()
    local_optima = local_agg.groupby("scenario")["unit_cost"].min().reset_index()
    local_optima.columns = ["scenario", "min_unit_cost"]

    s0_min = local_optima.loc[local_optima["scenario"] == "S0_baseline",
                              "min_unit_cost"].values[0]
    s3_min = local_optima.loc[local_optima["scenario"] == "S3_residual_hardening",
                              "min_unit_cost"].values[0]
    s4_min = local_optima.loc[local_optima["scenario"] == "S4_combined_adverse",
                              "min_unit_cost"].values[0]

    sensitivity_results.append({
        "scrap_rate": scrap_r,
        "raw_cost": raw_c,
        "tool_OP30": tool_c,
        "S0_unit_cost": s0_min,
        "S3_unit_cost": s3_min,
        "S4_unit_cost": s4_min,
        "S3_penalty_pct": 100.0 * (s3_min - s0_min) / s0_min,
        "S4_penalty_pct": 100.0 * (s4_min - s0_min) / s0_min,
    })

sensitivity_df = pd.DataFrame(sensitivity_results)

print(f"Sensitivity sweep complete: {len(sensitivity_df)} parameter combinations")
print()
print("Range of S3 unavoidable penalty across parameter sensitivity:")
print(f"  min:    {sensitivity_df['S3_penalty_pct'].min():.2f}%")
print(f"  median: {sensitivity_df['S3_penalty_pct'].median():.2f}%")
print(f"  max:    {sensitivity_df['S3_penalty_pct'].max():.2f}%")
print()
print("Range of S4 unavoidable penalty across parameter sensitivity:")
print(f"  min:    {sensitivity_df['S4_penalty_pct'].min():.2f}%")
print(f"  median: {sensitivity_df['S4_penalty_pct'].median():.2f}%")
print(f"  max:    {sensitivity_df['S4_penalty_pct'].max():.2f}%")

# Save
sensitivity_df.to_csv(VRATIO_OUTPUT_DIR / "cost_sensitivity.csv", index=False)
print(f"\nSensitivity table saved to {VRATIO_OUTPUT_DIR / 'cost_sensitivity.csv'}")

# Quick view of the most extreme cases
print("\nTop 3 highest S3 penalty cases:")
print(sensitivity_df.nlargest(3, "S3_penalty_pct").to_string(index=False))
print("\nTop 3 lowest S3 penalty cases:")
print(sensitivity_df.nsmallest(3, "S3_penalty_pct").to_string(index=False))


# In[25]:


# ============================================================
# Full snapshot backup with timestamp
# ============================================================
import shutil
from datetime import datetime

timestamp = datetime.now().strftime("%Y%m%d_%H%M")
backup_dir = VRATIO_OUTPUT_DIR / f"snapshot_{timestamp}"
backup_dir.mkdir(exist_ok=True)

files_to_backup = [
    # Raw sweep
    "sweep_raw_replications.csv",
    "sweep_summary.csv",
    "optima.csv",
    # Cost analysis
    "cost_raw_replications.csv",
    "cost_summary.csv",
    "cost_optima.csv",
    # Sensitivity
    "cost_sensitivity.csv",
    # Figures
    "figureA_production_vs_vratio.png",
    "figureB_unitcost_vs_vratio.png",
    "figureC_cost_optimal_comparison.png",
    "figureD_cost_decomposition.png",
]

copied = 0
for fname in files_to_backup:
    src = VRATIO_OUTPUT_DIR / fname
    if src.exists():
        shutil.copy(src, backup_dir / fname)
        copied += 1
        print(f"  ✓ {fname}")
    else:
        print(f"  ✗ {fname} (not found, skipped)")

print(f"\nSnapshot saved to: {backup_dir}")
print(f"Total files backed up: {copied}")


# In[ ]:




