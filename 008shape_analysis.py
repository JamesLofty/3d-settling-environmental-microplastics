#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 26 17:29:35 2025

@author: jameslofty
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Apr 17 13:00:34 2025

@author: Lofty
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import ScalarFormatter
from scipy import stats
# import scikit_posthocs as sp
from scipy.stats import linregress
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import scipy.stats as stats
import scikit_posthocs as sp

data_merged = pd.read_excel("004RESULTS/TOTALResults_data.xlsx")
# data_merged = data_merged[data_merged['file_id'] == '003velocitycoords\P1_26.xlsx']
# %%
vx, vy, vz = abs(data_merged["mean_vx_smooth"]), abs(data_merged["mean_vy_smooth"]), abs(data_merged["mean_vz_smooth"])
v_resultant = np.sqrt(vx**2 + vy**2)
data_merged["v_resultant"] = v_resultant

data_merged['ratio'] = vz/v_resultant

vx_std,vy_std,vz_std   = data_merged["std_vx_smooth"], data_merged["std_vy_smooth"], data_merged["std_vz_smooth"]
v_flux = np.sqrt(vx_std**2 + vy_std**2)

# %%
rho_f = 1000
mu = 0.001
g = 9.81

# %%
a = data_merged["a"]
b = data_merged["b"]
c = data_merged["c"]
Deqi = data_merged["Deqi"]
elongation = b / a
data_merged['elongation'] = elongation 
flatness =  c / b
data_merged['flatness'] = flatness
CSF = data_merged["CSF"]
ASF = (a*c)/((b)**2)
data_merged["ASF"] = ASF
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

data_merged['particle_shape'] = np.select(conditions, shapes, default='')
# %%

# Total drift values
total_drift = data_merged["total_drift"]
total_drift_gradient = data_merged["total_drift_gradient"]

lateral_drift_std = data_merged['lateral_drift_std']
lateral_drift_std_norm = lateral_drift_std /  (Deqi * 100)
data_merged["lateral_drift_std_norm"] = lateral_drift_std_norm

drift_norm = total_drift /  (Deqi * 100)
data_merged["drift_norm"] = drift_norm

# %%
tortuosity =  data_merged["tortuosity"]
for i, row in data_merged.iterrows():
    if row['tortuosity'] > 0.5:
        data_merged.at[i, 'traj_type'] = 'Nonlinear'
    else:
        if row['total_drift_gradient'] > 0.1:
            data_merged.at[i, 'traj_type'] = 'Straight drifting'
        else:
            data_merged.at[i, 'traj_type'] = 'Straight'
# %%
def plot_kde(data, column, xlabel, filename):
    # plt.figure(figsize=(2, 0.8))
    plt.figure(figsize=(2, 0.5))
    for shape in data['particle_shape'].unique():
        df = data[data["particle_shape"] == shape]
        # plt.hist(df[column])
        sns.kdeplot(
            df[column],
            label=shape,
            fill=True,
            alpha=0.1,
            cut=5,
            clip=(0, None),
            bw_adjust = 0.5
        )
        print(column, shape, np.mean(df[column]))

    ax = plt.gca()
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.get_major_formatter().set_scientific(False)
    plt.xlabel(xlabel)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    plt.xlim(0,)  # Ensures x-axis starts at 0
    # plt.legend()  # Uncomment if legend is needed
    plt.savefig(f"python_figures/{filename}.svg", format='svg')
    plt.show()

# Use the function for each variable
# plot_kde(data_merged, 'total_drift_gradient', '$ε$ (-)', 'total_drift_gradient')
# plot_kde(data_merged, 'drift_norm', 'Normalised drift ($δ^*$) (-)', 'drift norm')
# plot_kde(data_merged, 'tortuosity', '$ϕ$ (-)', 'Tortuosity')
# plot_kde(data_merged, 'lateral_drift_std_norm', "$σ^*$ (-)", 'lateral_drift_std')
plot_kde(data_merged, 'ratio', "$w / V$ (-)", 'ratio')
# plot_kde(data_merged, 'v_resultant', '$V$ (cm/s)', 'v_resultant')
# plot_kde(data_merged, 'mean_vz_smooth', '$w$ (cm/s)', 'mean_vz_smooth')

#%%

Re_deqi = (rho_f * (vz/100) * Deqi) / mu
data_merged['Re'] = Re_deqi

Re_a = (rho_f * (vz/100) * a) / mu
data_merged['Re_l1'] = Re_a

Re_c = (rho_f * (vz/100) * c) / mu
data_merged['Re_l3'] = Re_c

data_merged.to_excel("004RESULTS/publicationResults_data.xlsx")


def plot_kde_re(data, column, xlabel, filename):
    # plt.figure(figsize=(2, 0.8))
    plt.figure(figsize=(2, 0.5))
    for shape in data['particle_shape'].unique():
        df = data[data["particle_shape"] == shape]
        # plt.hist(df[column])
        sns.kdeplot(
            df[column],
            label=shape,
            fill=True,
            alpha=0.1,
            cut=5,
            clip=(0, None),
            bw = 0.3
        )
        
        print(column, shape, np.mean(df[column]))

    ax = plt.gca()
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.get_major_formatter().set_scientific(False)
    plt.xlabel(xlabel)
    plt.xscale('log')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    plt.xlim(0.1,1000)  
    ax.axvline(1, color='k', linestyle='--', linewidth=0.8, label="Laminar → Transitional")
    ax.axvline(980, color='k', linestyle='--', linewidth=0.8, label="Laminar → Transitional")

    
    # plt.legend()  # Uncomment if legend is needed
    plt.savefig(f"python_figures/{filename}.svg", format='svg')
    plt.show()
    
plot_kde_re(data_merged, 'Re', 'Re$_p$ (-)', 'Re')

# plot_kde_re(data_merged, 'Re', 'Re$_p = ρ_f w D_{eqi} / ν$ (-) ', 'Re')
# plot_kde_re(data_merged, 'Re_l1', 'Re$_p = ρ_f w L_{1} / ν$ (-) ', 'Re')
# plot_kde_re(data_merged, 'Re_l3', 'Re$_p = ρ_f w L_{3} / ν$ (-) ', 'Re')


# %%

rod = data_merged[data_merged["particle_shape"] == 'rod']
sphere = data_merged[data_merged["particle_shape"] == 'sphere']
blade = data_merged[data_merged["particle_shape"] == 'blade']
disk = data_merged[data_merged["particle_shape"] == 'disk']
#%%

shapes = {
    'rod': rod,
    'sphere': sphere,
    'blade': blade,
    'disk': disk
}

rows = []

for shape1 in shapes:
    for shape2 in shapes:
        if shape1 < shape2:  # Avoid duplicates and self-comparison
            ks_result = stats.ks_2samp(
                shapes[shape1]['mean_vz_smooth'].dropna(),
                shapes[shape2]['mean_vz_smooth'].dropna()
            )
            rows.append({
                'Shape 1': shape1,
                'Shape 2': shape2,
                'KS Statistic': ks_result.statistic,
                'p-value': ks_result.pvalue,
                'Significant': 'Yes' if ks_result.pvalue < 0.05 else 'No'
            })

# Convert list of results to DataFrame
results = pd.DataFrame(rows)

# Optional: nicely format p-values
results['p-value'] = results['p-value'].apply(lambda x: f"{x:.3e}")

# Display the results
print(results)

#%%%%
def plot_kde_shape(data, column, xlabel, filename):
    plt.figure(figsize=(1.7, 1))
    for shape in data['particle_shape'].unique():
        df = data[data["particle_shape"] == shape]
        sns.kdeplot(df[column], label=shape, fill=True, alpha=0.2,clip=(0, 1), bw = 0.3)
    ax = plt.gca()
    # ax.set_xscale('log')
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.get_major_formatter().set_scientific(False)
    plt.xlabel(xlabel)
    plt.ylabel('Density')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    plt.xlim(0,1)
    # plt.legend()  # Uncomment if legend is needed
    plt.savefig(f"python_figures/{filename}.svg", format='svg')
    plt.show()


# plot_kde_shape(data_merged, 'CSF', 'CSF (-)', 'CSF')


# %%

def plot_scatter(ax, data, x, y, xlabel, ylabel):
    # Plot each particle shape group
    for shape in data['particle_shape'].dropna().unique():
        df = data[data["particle_shape"] == shape].dropna(subset=[x, y, 'Re'])
        
        if df.empty:
            continue
        
        # size = df['Re']
        ax.scatter(df[x], df[y],
                   label=shape,
                   alpha = 0.8,
                   # s = 4,
                   # edgecolor="black",
                   # linewidth=0.4
                   )
        
        # ax.set_ylim(5,300)
        # ax.set_xlim(0,60)

    # Formatting
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.set_xscale('log')
    # ax.set_xscale('log')

    axes[1].legend()
    ax.set_xlabel(ylabel)
    ax.set_ylabel(xlabel)
    
    ax.set_xticks([5, 10, 20, 50, 100, 200])
    ax.set_xticklabels([5, 10, 20, 50, 100, 200]) 


# Create 2x2 grid
fig, axes = plt.subplots(1,2, figsize=(6, 3))

plot_scatter(axes[0], data_merged, 
              'ratio', 'drift_norm',
             '$δ^*$ (-)','$w$ / $V$ (-)')

plot_scatter(axes[1], data_merged, 
              'ratio','total_drift_gradient', 
             '$ε$ (-)','$w$ / $V$ (-)')

# plot_scatter(axes[2], data_merged, 'tortuosity', 'ratio', 
#              'Tortuosity ($ϕ$) (-)','$w$ / $V$ (-)')

# plot_scatter(axes[3], data_merged, 'lateral_drift_std_norm', 'ratio', 
#              'Std of lateral movement $σ^*$ (-)','$w$ / $V$ (-)')

# Adjust layout
plt.tight_layout()
plt.savefig("python_figures/Deqi_gradient_grid.svg", format='svg')
plt.show()





#%%

slope = 0.0006
depth = 3
g = 9.81
rho = 1000

tau = rho*g*depth*slope

ustar = np.sqrt(tau/rho)
print('ustar', ustar)

rouse = (data_merged['mean_vz_smooth']/100) / (ustar * 0.41)

print("rouse max",rouse.max())
print("rouse min",rouse.min())


# plot_kde(data_merged, 'rouse', "$w / V$ (-)", 'ratio')










Q = 2000
A = 3 * 200
V = Q/A 
print('Velocity', V)














# def plot_scatter_subplots(data):
#     fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=False)

#     plots = [
#         ("Re_l3", "tortuosity", "Re_p (L3)", "Tortuosity", "Tortuosity vs Re"),
#         ( "Re_l3", "drift_norm","Re_p (L3)", "Normalised Drift", "Normalised Drift vs Re"),
#         ("Re_l3", "total_drift_gradient",  "Re_p (L3)", "Drift gradient","Drift Gradient vs Re")
#     ]

#     for ax, (x, y, xlabel, ylabel, title) in zip(axes, plots):
#         for shape in data['particle_shape'].dropna().unique():
#             df = data[data["particle_shape"] == shape]
#             ax.scatter(df[x], df[y], label=shape, s=10)

#         # Formatting
#         ax.spines['right'].set_visible(False)
#         ax.spines['top'].set_visible(False)
#         ax.set_xscale('log')
#         ax.set_xlabel(xlabel)
#         ax.set_ylabel(ylabel)
#         ax.set_title(title, fontsize=10)
#         ax.axvline(1, color='k', linestyle='--', linewidth=0.8)
#         ax.axvline(1000, color='k', linestyle='--', linewidth=0.8)


#     # Put legend outside on the right
#     handles, labels = axes[0].get_legend_handles_labels()
#     fig.legend(handles, labels, loc="center right", frameon=False)

#     fig.tight_layout(rect=[0, 0, 0.85, 1])  # leave space for legend
#     plt.savefig("python_figures/Deqi_gradient_subplots.svg", format='svg')
#     plt.show()

# # Call function
# plot_scatter_subplots(data_merged)




