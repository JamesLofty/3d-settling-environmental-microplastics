
# -*- coding: utf-8 -*-
"""
Created on Fri May 30 09:54:20 2025

@author: Lofty
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.stats import binned_statistic_2d
import seaborn as sns
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
import matplotlib.cm as cm

velocities = pd.read_excel("004RESULTS/settling_velocity_summary.xlsx")
tracj = pd.read_excel("004RESULTS/settling_tracj_summary.xlsx")
data_prop = pd.read_excel("004RESULTS/X3D_Settling.xlsx")
data_mass = pd.read_excel("004RESULTS/Mass_Filtered.xlsx")

data_merged = pd.merge(data_prop, velocities, on="Particle_ID")
data_merged = pd.merge(data_merged, tracj, on="Particle_ID_repeat")
data_merged["Particle_ID"] = data_merged["Particle_ID_y"]
data_merged = pd.merge(data_merged, data_mass, on = "Particle_ID")

# %%%
data_merged['polymer_density'] = data_merged['Density_run']

#%%
data_merged.to_excel("004RESULTS/TOTALResults_data.xlsx")

# %%




