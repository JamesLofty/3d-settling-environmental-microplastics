# -*- coding: utf-8 -*-
"""
Created on Thu Apr 17 13:00:34 2025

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

data_merged = pd.read_excel("004RESULTS/TOTALResults_data.xlsx")

#%%
vx, vy, vz = abs(data_merged["mean_vx_smooth"]), abs(data_merged["mean_vy_smooth"]), abs(data_merged["mean_vz_smooth"])
v_resultant = np.sqrt(vx**2 + vy**2)
data_merged["v_resultant"] = v_resultant

vx_std,vy_std,vz_std   = data_merged["std_vx_smooth"], data_merged["std_vy_smooth"], data_merged["std_vz_smooth"]
v_flux = np.sqrt(vx_std**2 + vy_std**2)

# %%
rho_f = 1000
mu = 0.001
g = 9.81

# %%
density_polymer = data_merged['polymer_density']
# %%%
a = data_merged["a"]
b = data_merged["b"]
c = data_merged["c"]
Deqi = data_merged["Deqi"]# (a*b*c)**(1/3)
elongation = b / a
data_merged['elongation'] = elongation 
flatness =  c / b
data_merged['flatness'] = flatness

# %%
conditions = [
    (data_merged['elongation'] > 0.66) & (data_merged['flatness'] < 0.66),   # disk
    (data_merged['elongation'] < 0.66) & (data_merged['flatness'] < 0.66),   # blade
    (data_merged['elongation'] < 0.66) & (data_merged['flatness'] > 0.66),   # rod
    (data_merged['elongation'] > 0.66) & (data_merged['flatness'] > 0.66),   # sphere
]
shapes = ['disk', 'blade', 'rod', 'sphere']
data_merged['particle_shape'] = np.select(conditions, shapes, default='undefined')

environment = data_merged['Environment']
media = data_merged['Media']
location = data_merged['Location']
material = data_merged['Material']
material_counts = data_merged['Material'].value_counts(normalize=True)
materials_to_reclassify = material_counts[material_counts < 0.02].index
data_merged['Material_reclass'] = data_merged['Material'].apply(
    lambda x: 'Other plastic' if x in materials_to_reclassify else x
)
environment_and_media = environment + " " + media
data_merged['environment_and_media'] = environment_and_media


percentage = (data_merged['particle_shape'] == 'sphere').mean() * 100
print(percentage)
# print((data_merged['Material_reclass'] == 'PE').mean() * 100)
#%%

markers = ['o', 's', '^', 'D', 'v']
envs = data_merged['environment_and_media'].unique()
materials = data_merged['Material_reclass'].unique()
colors = plt.cm.Dark2(np.linspace(0, 1, len(materials)))

marker_map = {env: markers[i % len(markers)] for i, env in enumerate(envs)}
color_map = {mat: colors[i % len(colors)] for i, mat in enumerate(materials)}

# Plot
fig, ax = plt.subplots(figsize=(4,4))



for mat in materials:
    df_mat = data_merged[data_merged['Material_reclass'] == mat]
    for env in envs:
        df = df_mat[df_mat['environment_and_media'] == env]
        ax.scatter(df['c'] / df['b'],
                   df['b'] / df['a'],
                   marker=marker_map[env],
                   facecolor=color_map[mat],
                   s = (df['Deqi'] ** 3) * 100000000000,
                   alpha=0.5)
        
        ax.scatter(df['c'] / df['b'],
                   df['b'] / df['a'],
                   marker=marker_map[env],
                   edgecolor = color_map[mat],
                   facecolor='none',
                   s = (df['Deqi'] ** 3) * 100000000000,
                   alpha=1)

# Legends
marker_handles = [mlines.Line2D([], [], color='grey', 
                                marker=marker_map[env], 
                                linestyle='None',
                                markersize=8, 
                                label=env) for env in envs]
color_handles = [mpatches.Patch(color=color_map[mat], label=mat) for mat in materials]

sizes = [0.5, 1, 2]
size_handles = [plt.scatter([], [], s=(s**3)* 100, 
                            edgecolor='gray',
                            facecolor='none',
                            label=f' {s}', 
                            alpha=1)
                for s in sizes]

# Show legends separately
legend1 = ax.legend(handles=marker_handles, title="Environmental media",
                     loc='upper left', bbox_to_anchor=(1.05, 1))
ax.add_artist(legend1)

# Second legend (Material - Color)
legend2 = ax.legend(handles=color_handles, title="Polymer",
                    bbox_to_anchor=(1.05, 0.65), loc='upper left', ncol = 2)

ax.add_artist(legend2)
# Third legend (a - Size)
legend3 = ax.legend(handles=size_handles, title="Deqi (mm)",
                     loc='lower left', bbox_to_anchor=(1.6, 0.65))



plt.xlabel("$FL$ ($L_3$/$L_2$)")
plt.ylabel("$EL$ ($L_2$/$L_1$)")
plt.vlines(0.66, 0, 1, color='k', ls="--", zorder = 0)
plt.hlines(0.66, 0, 1, color='k', ls="--", zorder = 0)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.savefig("python_figures/size_shape_polymer.svg", format='svg')

plt.show()

#%%