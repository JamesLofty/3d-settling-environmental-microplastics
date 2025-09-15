# -*- coding: utf-8 -*-
"""
Created on Fri May 23 14:13:08 2025

@author: Lofty
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import re
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from scipy import stats

file_path = "003velocitycoords/*.xlsx"
files = glob.glob(file_path)

#%%
"""LETS PUT ALL THE DATA TOGETHER"""
all_data = pd.concat(
    [df.assign(file_id=file) for file in files for df in [pd.read_excel(file, engine="openpyxl")]],
    ignore_index=True
)

# all_data = all_data[(all_data['z_smooth'] >= -20) & (all_data['z_smooth'] <= 0)]

ID = all_data['file_id']

# %%

# fig = plt.figure(figsize=(3,3))
# ax = fig.add_subplot(111, projection='3d')

# for file in ID.unique():
#     fig = plt.figure(figsize=(5, 5))
#     ax = fig.add_subplot(111, projection='3d')
#     df = all_data[all_data['file_id'] == file]
#     ax.scatter(df['x_smooth'], 
#             df['y_smooth'],
#             df['z_smooth'])
#     # ax.set_title(file)
#     ax.view_init(elev=20, azim=60)
#     ax.set_xlabel('y (cm)')
#     ax.set_ylabel('x (cm)')
#     ax.set_zlabel('z (cm)')
#     ax.set_box_aspect([1, 1, 3])  
#     ax.set_xlim(-2,2)
#     ax.set_ylim(-2,2)
#     ax.set_zlim(-20,0)
    
#     ax.set_xticks([-2,  0, 2])
#     ax.set_yticks([-2,  0,  2])
#     ax.set_zticks([-20, -15, -10, -5, 0])
#     # plt.tight_layout()
#     ax.grid(False)
#     ax.set_title(file)
#     ax.zaxis.set_tick_params(pad=10) 
#     ax.xaxis.set_tick_params(pad=-1) 
#     ax.yaxis.set_tick_params(pad=-1) 


# plt.savefig("python_figures/trajectories_all.svg", format='svg')

plt.show()

#%%


# # file_id_to_plot =  '003velocitycoords\B2_66.xlsx'  # Adjust if your actual file_id is 'B4_66.xlsx'
# # file_id_to_plot = '003velocitycoords/B1_1.2.xlsx'

# fig = plt.figure(figsize=(3, 3))
# ax = fig.add_subplot(111, projection='3d')

# # df = all_data[all_data['file_id'] == file_id_to_plot]
# df = all_data[all_data['file_id']]


# ax.plot([0, 0], [0, 0], [0, -20], color='red', linestyle='--', linewidth=1.5)

# ax.plot(df['x_smooth'], 
#         df['y_smooth'],
#         df['z_smooth'],
#         lw =2, c = 'b')

# ax.plot(df['x_smooth'], df['y_smooth'], zs=-20, zdir='z', color='gray', alpha=0.3)
# ax.plot(df['x_smooth'], zs=-1, ys=df['z_smooth'], zdir='y', color='gray', alpha=0.3)
# ax.plot([-1] * len(df), df['y_smooth'], df['z_smooth'], color='gray', alpha=0.3)

# # #########################
# # Fit x and y as functions of z (not time)
# slope_x, intercept_x, _, _, _ = stats.linregress(df['z_smooth'], df['x_smooth'])
# slope_y, intercept_y, _, _, _ = stats.linregress(df['z_smooth'], df['y_smooth'])

# # Start at (0, 0, 0) and end at the max depth (most negative z)
# z_min = df['z_smooth'].min()  # Most negative (e.g., -20)
# z_max = 0  # Starting point

# # Compute x and y at z_min (lowest point)
# x_trend_end = intercept_x + slope_x * z_min
# y_trend_end = intercept_y + slope_y * z_min

# # Plot the corrected trend (in green)
# ax.plot(
#     [0, x_trend_end],  # x goes from 0 to drifted position
#     [0, y_trend_end],  # y goes from 0 to drifted position
#     [0, z_min],        # z goes from 0 to min (e.g., -20)
#     color='green', linestyle='--', linewidth=2, label='Drift Trend'
# )

# ###############################

# # ax.set_title(file_id_to_plot)
# ax.view_init(elev=20, azim=60)
# ax.set_xlabel('y (cm)')
# ax.set_ylabel('x (cm)')
# ax.set_zlabel('z (cm)')
# ax.set_box_aspect([1, 1, 2])  

# # (x, y) in axis coordinates

# ax.set_xlim(-1, 1)
# ax.set_ylim(-1, 1)
# ax.set_zlim(-20, 0)

# ax.set_xticks([-1, 0, 1])
# ax.set_yticks([-1, 0, 1])
# ax.set_zticks([-20, -15, -10, -5, 0])

# ax.zaxis.set_tick_params(pad=10) 
# ax.xaxis.set_tick_params(pad=-1) 
# ax.yaxis.set_tick_params(pad=-1) 

# ax.grid(False)

# # plt.savefig("python_figures/trajectory_B4_66.svg", format='svg')
# plt.show()


# %%
summary_data = []

for file in ID.unique():
    df = all_data[all_data['file_id'] == file]
    
    if df.empty:
        continue  # skip to next file if no data found
        
    # print(len(df))
    
# ============================
# Regression based drifting(FINAL)
# ============================
    slope_x, intercept_x, _, _, _ = stats.linregress(df['z_smooth'], df['x_smooth'])
    slope_y, intercept_y, _, _, _ = stats.linregress(df['z_smooth'], df['y_smooth'])
    
    # ===== 2. Find Endpoint of Regression Line =====
    z_min = df['z_smooth'].min()  
    x_end = intercept_x + slope_x * z_min
    y_end = intercept_y + slope_y * z_min
    
    # ===== 3. Calculate Total Drift (3D Euclidean Distance) =====
    total_drift = np.sqrt(x_end**2 + y_end**2)
    
    # ===== 3. Calculate Grdaient ) =====
    delta_z = abs(df['z_smooth'].iloc[0] - df['z_smooth'].iloc[-1])
        
    total_drift_gradient = total_drift / delta_z
    
# ============================
# Standard devation of x and y relative to dritfing motion
# ============================ 
    
    unit_dx = x_end  / total_drift
    unit_dy = y_end  / total_drift
    
    perp_dx = -unit_dy
    perp_dy = unit_dx
    
    deviations = []
    for z, x, y in zip(df['z_smooth'], df['x_smooth'], df['y_smooth']):
        # Calculate expected position on regression line at this z
        x_expected = intercept_x + slope_x * z
        y_expected = intercept_y + slope_y * z
        
        # Vector from expected position to actual position
        vec_x = x - x_expected
        vec_y = y - y_expected
        
        # Project onto perpendicular direction (dot product)
        deviation = vec_x * perp_dx + vec_y * perp_dy
        deviations.append(deviation)
    
    # Standard deviation of lateral drift from regression line
    lateral_drift_std = np.std(deviations)

    
# # ============================
# # Drift (netwise)
# # ============================

#     dx = df['x_smooth'].iloc[-1] - df['x_smooth'].iloc[0]
#     dy = df['y_smooth'].iloc[-1] - df['y_smooth'].iloc[0]
#     total_drift = np.sqrt(dx**2 + dy**2)

    # delta_z = abs(df['z_smooth'].iloc[0] - df['z_smooth'].iloc[-1])

    # total_drift_gradient = total_drift / delta_z
    
    
# # ============================
# # Drift (integral)
# # ============================

#     dx_j = df['x_smooth'].diff()
#     dy_j = df['y_smooth'].diff()

#     stepwise_lateral_drift = np.sqrt(dx_j**2 + dy_j**2)
    
#     drift_integral = np.sum(stepwise_lateral_drift)
        
#     drift_gradient_integral = drift_integral / delta_z


# # ============================
# # Drift (pointwise)
# # ============================
#     dx_i = df['x_smooth'].diff()
#     dy_i = df['y_smooth'].diff()
#     dz_i = df['z_smooth'].diff()
#     # print(dz)
    
#     drift_i = np.sqrt(dx_i**2 + dy_i**2)
#     drift_i = np.mean(drift_i)
    
#     drift_gradient_i = drift_i / dz_i
#     drift_gradient_i = np.mean(drift_gradient_i)
#     drift_gradient_i = abs(drift_gradient_i)

#     # print(drift_gradient_i)
    
# ###################################################################
#     # ============================
#     # Radial Deviation
#     # ============================
    
    # x0, y0 = 0, 0
    # radial_deviation = np.sqrt((df['x_smooth']- x0)**2 + (df['y_smooth'] - y0)**2)
    # radial_deviation_mean = np.mean(radial_deviation)
    
# ###################################################################
#     # ============================
#     # Tortuosity
#     # ============================
    
    dx = np.diff(df['x_smooth'])
    dy = np.diff(df['y_smooth'])
    dz = np.diff(df['z_smooth'])
    path_length = np.sum(np.sqrt(dx**2 + dy**2 + dz**2))
        
    # print(path_length)
    
    if len(df['x_smooth']) >= 2:
        straight_line = np.sqrt(
            (df['x_smooth'].iloc[-1] - df['x_smooth'].iloc[0])**2 +
            (df['y_smooth'].iloc[-1] - df['y_smooth'].iloc[0])**2 +
            (df['z_smooth'].iloc[-1] - df['z_smooth'].iloc[0])**2
        )
        
        tortuosity = (path_length - straight_line) / straight_line  
        tortuosity = tortuosity* 100 
        # if straight_line != 0 else np.nan
    
        print(tortuosity)
        
    if tortuosity > 0.1:
        traj_type = "Nonlinear"
        traj_type_num = 1
    else:
        traj_type = "something else"
        traj_type_num = 1
        
# ###################################################################
#     # ============================
#     # Settlign gradient - test for equilibrium settling 
#     # ============================
     
        
        
        

    summary_data.append({
    'file_id': file,
    # 'traj_type': traj_type,
    # 'traj_type_num': traj_type_num,
    'total_drift': total_drift,
    'total_drift_gradient': total_drift_gradient,
    
    # 'drift_integral':drift_integral,
    # 'drift_gradient_integral':drift_gradient_integral,
    'lateral_drift_std':lateral_drift_std,
    # 'drift_i': drift_i,
    # 'drift_gradient_i': drift_gradient_i,
    # 'radial_deviation': radial_deviation_mean,
    'tortuosity': tortuosity,
})

summary_df = pd.DataFrame(summary_data)

plt.figure()
sns.kdeplot(summary_df['total_drift'])
plt.title('KDE of Total Drift')
plt.show()

plt.figure()
sns.kdeplot(summary_df['total_drift_gradient'])
plt.title('KDE of total_drift_gradient')
plt.show()


# Extract the filename without path first
summary_df['Particle_ID_repeat'] = summary_df['file_id'].str.extract(r'([^\\/]+)\.xlsx')

# Remove the decimal suffix after underscore if present
summary_df['Particle_ID'] = summary_df['Particle_ID_repeat'].str.replace(r'\.\d+$', '', regex=True)


summary_df.to_excel('004RESULTS/settling_tracj_summary.xlsx', index=False)

# %%



for file_id_to_plot in all_data['file_id'].unique():

    df = all_data[all_data['file_id'] == file_id_to_plot]

    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_subplot(111, projection='3d')

    # Plot vertical red line
    ax.plot([0, 0], [0, 0], [0, -20], color='red', linestyle='--', linewidth=1.5)

    # Plot the main trajectory
    ax.plot(df['x_smooth'], df['y_smooth'], df['z_smooth'], lw=2, c='b')

    # Ground projections
    ax.plot(df['x_smooth'], df['y_smooth'], zs=-20, zdir='z', color='gray', alpha=0.3)
    ax.plot(df['x_smooth'], zs=-1, ys=df['z_smooth'], zdir='y', color='gray', alpha=0.3)
    ax.plot([-1] * len(df), df['y_smooth'], df['z_smooth'], color='gray', alpha=0.3)

    
# #########################
    # Fit x and y as functions of z (not time)
    slope_x, intercept_x, _, _, _ = stats.linregress(df['z_smooth'], df['x_smooth'])
    slope_y, intercept_y, _, _, _ = stats.linregress(df['z_smooth'], df['y_smooth'])
    
    # Start at (0, 0, 0) and end at the max depth (most negative z)
    z_min = df['z_smooth'].min()  # Most negative (e.g., -20)
    z_max = 0  # Starting point
    
    # Compute x and y at z_min (lowest point)
    x_trend_end = intercept_x + slope_x * z_min
    y_trend_end = intercept_y + slope_y * z_min
    
    # Plot the corrected trend (in green)
    ax.plot(
        [0, x_trend_end],  # x goes from 0 to drifted position
        [0, y_trend_end],  # y goes from 0 to drifted position
        [0, z_min],        # z goes from 0 to min (e.g., -20)
        color='green', linestyle='--', linewidth=2, label='Drift Trend'
    )
    
    ###############################

    # Axis labels and limits
    ax.set_xlabel('y (cm)')
    ax.set_ylabel('x (cm)')
    ax.set_zlabel('z (cm)')
    ax.set_box_aspect([1, 1, 2])

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-20, 0)

    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_zticks([-20, -15, -10, -5, 0])

    ax.zaxis.set_tick_params(pad=10)
    ax.xaxis.set_tick_params(pad=-1)
    ax.yaxis.set_tick_params(pad=-1)

    ax.grid(False)

    plt.tight_layout()
    plt.show()

