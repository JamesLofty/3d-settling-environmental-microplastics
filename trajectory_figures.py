#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 25 11:49:13 2025

@author: jameslofty
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import re
import math

file_path = "003velocitycoords/*.xlsx"
files = glob.glob(file_path)

#%%
"""LETS PUT ALL THE DATA TOGETHER"""
all_data = pd.concat(
    [df.assign(file_id=file) for file in files for df in [pd.read_excel(file)]],
    ignore_index=True
)

all_data = all_data[(all_data['z_smooth'] >= -20) & (all_data['z_smooth'] <= 0)]
ID = all_data['file_id']

#%%

selected_files = ['003velocitycoords\P1_26.xlsx',
                  '003velocitycoords\B3_11.xlsx',
                  '003velocitycoords\B4_66.xlsx',
                  '003velocitycoords\B4_15.xlsx',
                 
# B3_11

# selected_files = ['003velocitycoords/P1_26.xlsx',
#                   '003velocitycoords/P4_84.2.xlsx',
#                   '003velocitycoords/B4_66.xlsx',
#                   '003velocitycoords/B4_15.xlsx',
#                   ]  
# for file in ID.unique():
# Determine subplot grid size
num_files = len(selected_files)
cols = 4  
rows = 1

# fig = plt.figure(figsize=(10,10))  # Adjust figure size as needed
# for i, file in enumerate(selected_files):
#     df = all_data[all_data['file_id'] == file]
#     plt.scatter(df['elongation'], df['flatness'])
#     plt.xlim(0,1)
#     plt.ylim(0,1)
    
# plt.show()
    
    


fig = plt.figure(figsize=(10,10))  # Adjust figure size as needed
for i, file in enumerate(selected_files):
    df = all_data[all_data['file_id'] == file]
 
    
    ax = fig.add_subplot(rows, cols, i + 1, projection='3d')

    # Main 3D trajectory
    ax.plot(df['x_smooth'], df['y_smooth'], df['z_smooth'], color='blue')

    # Shadow projections
    ax.plot(df['x_smooth'], df['y_smooth'], zs=-21, zdir='z', color='gray', alpha=0.3)
    ax.plot(df['x_smooth'], zs=-1, ys=df['z_smooth'], zdir='y', color='gray', alpha=0.3)
    ax.plot([-1] * len(df), df['y_smooth'], df['z_smooth'], color='gray', alpha=0.3)

    # Titles and labels
    # ax.set_title(file)
    ax.view_init(elev=10, azim=20)
    ax.set_xlabel('Y (cm)',labelpad=-5)
    ax.set_ylabel('X (cm)',labelpad=-5)
    ax.set_zlabel('Z (cm)',labelpad=20)

    # Axis limits
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-21, 0)
    
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    # ax.set_xticks([-0.5, 0, 0.5])
    # ax.set_yticks([-0.5, 0, 0.5])
    
    ax.xaxis.set_tick_params(pad=-1)
    ax.yaxis.set_tick_params(pad=-1)
    ax.zaxis.set_tick_params(pad=9)

    # Turn off grid
    ax.grid(False)

    # Keep aspect ratio
    ax.set_box_aspect([1, 1, 3])
    
plt.tight_layout()
plt.savefig("python_figures/trajectories" +".svg", format='svg')
# plt.savefig("python_figures/trajectories" + str(i) + ".svg", format='svg')
plt.show()
# %%


# fig = plt.figure(figsize=(4, 4))
# ax = fig.add_subplot(111, projection='3d')  # Create 3D subplot

# # Loop through each unique ID
# for file in ID.unique():
#     df = all_data[all_data['file_id'] == file]

#     # Main 3D trajectory
#     ax.plot(df['x_smooth'], df['y_smooth'], df['z_smooth'])

#     # # Shadow projections
#     ax.plot(df['x_smooth'], df['y_smooth'], zs=-21, zdir='z', color='gray', alpha=0.3)
#     # ax.plot(df['x_smooth'], zs=-0.5, ys=df['z_smooth'], zdir='y', color='gray', alpha=0.3)
#     # ax.plot([-0.5] * len(df), df['y_smooth'], df['z_smooth'], color='gray', alpha=0.3)

# # Set view angle
# ax.view_init(elev=10, azim=20)

# # Labels
# ax.set_xlabel('X (cm)', labelpad=-5)
# ax.set_ylabel('Y (cm)', labelpad=-5)
# ax.set_zlabel('Z (cm)', labelpad=20)

# # Axis limits
# ax.set_xlim([-2, 2])
# ax.set_ylim([-2, 2])
# ax.set_zlim([-21, 0])

# # Ticks
# ax.set_xticks([-2, 0, 2])
# ax.set_yticks([-2, 0, 2])
# ax.xaxis.set_tick_params(pad=-1)
# ax.yaxis.set_tick_params(pad=-1)
# ax.zaxis.set_tick_params(pad=9)

# # Grid and aspect
# ax.grid(False)
# ax.set_box_aspect([1, 1, 2.5])

# plt.tight_layout()
# plt.savefig("python_figures/ALL_trajectories.svg", format='svg')
# plt.show()


# for file in ID.unique():
#     fig = plt.figure(figsize=(4, 4))
#     ax = fig.add_subplot(111, projection='3d')
    
#     df = all_data[all_data['file_id'] == file]

#     # Main 3D trajectory
#     ax.plot(df['x_smooth'], df['y_smooth'], df['z_smooth'], color='blue', label='Trajectory')
#     # ax.scatter(df['x_smooth'], df['y_smooth'], df['z_smooth'], c= df['v_x_smooth'], label='Trajectory')

#     # Shadow projections
#     ax.plot(df['x_smooth'], df['y_smooth'], zs=-21, zdir='z', color='gray', alpha=0.3, label='XY Projection')
#     ax.plot(df['x_smooth'], zs=-1, ys=df['z_smooth'], zdir='y', color='gray', alpha=0.3, label='XZ Projection')
#     ax.plot([-1] * len(df), df['y_smooth'], df['z_smooth'], color='gray', alpha=0.3, label='YZ Projection')

#     # Titles and labels
#     ax.set_title(file)
#     ax.view_init(elev=10, azim=20)
#     ax.set_xlabel('Y (cm)')
#     ax.set_ylabel('X (cm)')
#     ax.set_zlabel('Z (cm)')

#     # Axis limits
#     ax.set_xlim(-1,1)
#     ax.set_ylim(-1,1)
#     ax.set_zlim(-21,0)

#     # Turn off grid
#     ax.grid(False)

#     # Keep aspect ratio
#     ax.set_box_aspect([1, 1, 3])

#     # Optional: legend
#     # ax.legend()

# plt.show() 
