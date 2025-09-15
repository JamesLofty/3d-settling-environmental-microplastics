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
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from matplotlib.ticker import ScalarFormatter
from matplotlib.colors import Normalize
from matplotlib import cm
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata


data_merged = pd.read_excel("004RESULTS/TOTALResults_data.xlsx")
# data_merged = data_merged[data_merged['file_id'] == '003velocitycoords\P1_26.xlsx']
# %%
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
# %%%
a = data_merged["a"]
b = data_merged["b"]
c = data_merged["c"]
Deqi = data_merged["Deqi"]
elongation = b / a
data_merged['elongation'] = elongation 
flatness =  c / b
data_merged['flatness'] = flatness
CSF = data_merged["CSF"]
D_dimless = data_merged["D_dimless"]
sphericity = data_merged["Sphericity"]
circularity = data_merged["Circularity"]
# %%
conditions = [
    (data_merged['elongation'] >= 0.66) & (data_merged['flatness'] < 0.66),   # disk
    (data_merged['elongation'] < 0.66) & (data_merged['flatness'] < 0.66),    # blade
    (data_merged['elongation'] < 0.66) & (data_merged['flatness'] >= 0.66),   # rod
    (data_merged['elongation'] >= 0.66) & (data_merged['flatness'] >= 0.66),  # sphere
]
shapes = ['disk', 'blade', 'rod', 'sphere']
data_merged['particle_shape'] = np.select(conditions, shapes, default='undefined')
# %%

# Total drift values
total_drift = data_merged["total_drift"]
total_drift_gradient = data_merged["total_drift_gradient"]

drift_norm = total_drift /  ( Deqi* 100)
data_merged["drift_norm"] = drift_norm

# %%
tortuosity =  data_merged["tortuosity"]
for i, row in data_merged.iterrows():
    if row['tortuosity'] > 0.5:
        data_merged.at[i, 'traj_type'] = 'Nonlinear'
    else:
        if row['total_drift_gradient'] >= 0.1:
            data_merged.at[i, 'traj_type'] = 'Linear drifting'
        else:
            data_merged.at[i, 'traj_type'] = 'Linear'
#%%

# Setup
# Marker setup for different trajectory types
markers = ['v', '*', '>', 'D', 'v']
envs = data_merged['traj_type'].unique()
marker_map = {env: markers[i % len(markers)] for i, env in enumerate(envs)}

# Initialize plot
fig, ax = plt.subplots(figsize=(4, 4))

# Scatter plot for each trajectory type
for env in envs:
    df = data_merged[data_merged['traj_type'] == env]
    ax.scatter(df['c'] / df['b'],
               df['b'] / df['a'],
               marker=marker_map[env],
               s=(df['drift_norm'] **  1.5) * 1,
               # s=(df['total_drift_gradient'] **  2) * 20000,
               alpha=0.7,
               edgecolor='k', linewidth=0.3
               # c=cmap(norm(df['drift_norm']))
               )

    

# Marker shape legend (traj_type) 
marker_handles = [mlines.Line2D([], [], 
                                # color='grey',
                                marker=marker_map[env]
                                ,
                                linestyle='None',
                                markersize=8,
                                label=env) for env in envs]
marker_legend = ax.legend(handles=marker_handles,
                          title='Trajectory Type',
                          loc='upper left',
                          frameon=True)
ax.add_artist(marker_legend)

# Size legend for normalized drift
size_legend_vals = [5,10,25,50]
size_handles = [plt.scatter([], [], 
                            s=(val  ** 1.5) * 1, 
                            color='gray', 
                            alpha=0.7, 
                            edgecolor='k', 
                            linewidth=0.3) for val in size_legend_vals]
size_labels = [f"{val}" for val in size_legend_vals]
size_legend = ax.legend(size_handles, 
                        size_labels,
                        title='$δ^*$(-)', 
                        labelspacing=0.5, 
                        loc='lower left',
                        frameon=True)
ax.add_artist(size_legend)

# Colorbar for settling velocity
# sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
# sm.set_array([])  # For older Matplotlib versions
# cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
# cbar.set_label("Settling Velocity (cm/s)")

# Axes labels and formatting
plt.xlabel("$FL$ ($L_3$/$L_2$)")
plt.ylabel("$EL$ ($L_2$/$L_1$)")
plt.vlines(0.66, 0, 1, color='k', ls="--", zorder = 0)
plt.hlines(0.66, 0, 1, color='k', ls="--", zorder = 0)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# Save and display
# plt.tight_layout()
plt.savefig("python_figures/drift_traj_type.svg", format='svg')
plt.show()
# %%
markers = ['v', '*', '>', 'D', 'v']
envs = data_merged['traj_type'].unique()
marker_map = {env: markers[i % len(markers)] for i, env in enumerate(envs)}


# Normalize and colormap for v_resultant
norm = Normalize(vmin=(data_merged['mean_vz_smooth']).min(), 
                 vmax=(data_merged['mean_vz_smooth']).max())
cmap = cm.viridis_r  # Choose colormap

# Plot
fig, ax = plt.subplots(figsize=(4, 4))

for env in envs:
    df = data_merged[data_merged['traj_type'] == env]
    
    scatter = ax.scatter(df['c'] / df['b'],
                         df['b'] / df['a'],
                         marker=marker_map[env],
                         # c=cmap(norm(df['mean_vz_smooth'])),
                         s=(df['mean_vz_smooth']**2.5)*50,
                         # s = 100,
                         alpha=0.7,
                         edgecolor='k', linewidth=0.3)

# Legends for marker shape (traj_type)
marker_handles = [mlines.Line2D([], [], color='grey',
                                marker=marker_map[env],
                                linestyle='None',
                                markersize=8,
                                label=env) for env in envs]


# Create legend handles with corresponding sizes
sizes = [0.5, 1, 2, 3]
scaled_sizes = [(s**2.5)*50 for s in sizes]

size_handles = [plt.scatter([], [], s=ss, 
                            edgecolor='gray',
                            facecolor='none',
                            label=f'{s}',
                            alpha=1)
                for s, ss in zip(sizes, scaled_sizes)]

# Add the size legend to the plot
size_legend = ax.legend(size_handles, [f"{s}" for s in sizes], title='$w$ (cm/s)', labelspacing=0.5, loc='lower left')
ax.add_artist(size_legend)


# # Add the size legend to the plot
# size_legend = ax.legend(size_handles, size_labels, title='$w$ (cm/s)', labelspacing=0.5, loc='lower left')
# ax.add_artist(size_legend)

# Add colorbar for v_resultant
# sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
# sm.set_array([])  # Only needed for older Matplotlib versions
# cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
# cbar.set_label("Settling velocity (cm/s)")

# Axes and formatting
plt.xlabel("$FL$ ($L_3$/$L_2$)")
plt.ylabel("$EL$ ($L_2$/$L_1$)")
plt.vlines(0.66, 0, 1, color='k', ls="--", zorder = 0)
plt.hlines(0.66, 0, 1, color='k', ls="--", zorder = 0)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# plt.tight_layout()
plt.savefig("python_figures/velocities_size_colour.svg", format='svg')
plt.show()


#%%








# # %%
# Re = (rho_f * (vz/100) * Deqi) / mu

# variables_df = pd.DataFrame({
#     "vz": vz,
#     "v_resultant": v_resultant,
#     "Re": Re,
#     "elongation": elongation,
#     "flatness": flatness,
#     "CSF": CSF,
#     "Deqi":Deqi,
#     "tortuosity": tortuosity,
#     "drift_norm" : drift_norm,
#     "drift_gradient" : data_merged["total_drift_gradient"]
# })


# # Create the pairplot
# sns.pairplot(
#     variables_df,
#     palette="viridis",
#     corner=True,
#     plot_kws={"alpha": 0.6, "s": 10},
#     height=1.5,
#     aspect=1
# )
# plt.suptitle("Multivariate Relationships", y=1.02)
# plt.tight_layout()
# plt.show()



