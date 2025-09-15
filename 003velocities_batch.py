# -*- coding: utf-8 -*-
"""
Created on Wed Apr  9 10:03:27 2025

@author: Lofty
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess
import re

import cv2

def calculate_velocities(data, name):
    x_smooth = np.asarray(data['x_smooth'])
    y_smooth = np.asarray(data['y_smooth'])
    z_smooth = np.asarray(data['z_smooth'])
    
    x_raw = np.asarray(data['x_raw'])
    y_raw = np.asarray(data['y_raw'])
    z_raw = np.asarray(data['z_raw'])
    
    tp = np.asarray(data['tp'])

    framerate = 1 / 60  # Assuming constant time step

    tp_seconds = framerate * tp
    
    distance = z_smooth[-1] - z_smooth[0]
    time_elapsed = tp_seconds[-1] - tp_seconds[0]         # seconds
    
    velocity = distance / time_elapsed                # cm/s
    # print("Average velocity (cm/s):", velocity)
    
    #########

    v_x_smooth = np.gradient(x_smooth, tp_seconds)
    v_y_smooth = np.gradient(y_smooth, tp_seconds)
    v_z_smooth = np.gradient(z_smooth, tp_seconds)
    # print("Average velocity diff (cm/s):", v_z_smooth.mean())
    
    v_x_raw = np.gradient(x_raw, tp_seconds)
    v_y_raw = np.gradient(y_raw, tp_seconds)
    v_z_raw = np.gradient(z_raw, tp_seconds)
    
    v_z_smooth_full = (z_smooth[-1] - z_smooth[0]) / time_elapsed
    # print("Full z_smooth velocity (cm/s):", v_z_smooth_full)
    
    v_z_smooth_mag = np.sqrt(v_x_smooth**2 + v_y_smooth**2 + v_z_smooth**2)
    # print("Mag z_smooth velocity (cm/s):", v_z_smooth_mag)

    V_resultant = np.sqrt(v_x_smooth**2 + v_y_smooth**2)
    V_resultant_std = np.sqrt(v_x_smooth**2 + v_y_smooth**2)

    a_x_smooth = np.gradient(v_x_smooth, tp_seconds)
    a_y_smooth = np.gradient(v_y_smooth, tp_seconds)
    a_z_smooth = np.gradient(v_z_smooth, tp_seconds)
    
    #########
    
    threshold = 1
    spikes = np.where(
        (np.abs(a_x_smooth) > threshold) |
        (np.abs(a_y_smooth) > threshold) |
        (np.abs(a_z_smooth) > threshold)
    )[0]

    # Suppress spikes in velocities
    v_x_smooth[spikes] = np.nan
    v_y_smooth[spikes] = np.nan
    v_z_smooth[spikes] = np.nan
    
    depth = np.array(z_smooth)
    
    
    thres = 3
    def iqr_mask(arr):
        Q1, Q3 = np.nanpercentile(arr, [25, 75])
        IQR = Q3 - Q1
        return (arr >= Q1 - thres * IQR) & (arr <= Q3 + thres * IQR)

    mask_x = iqr_mask(v_x_smooth)
    mask_y = iqr_mask(v_y_smooth)
    mask_z = iqr_mask(v_z_smooth)

    # Combine masks to keep only values within IQR for all components
    combined_mask = mask_x & mask_y & mask_z

    # Apply the combined mask
    x_smooth = np.where(combined_mask, x_smooth, np.nan)
    y_smooth = np.where(combined_mask, y_smooth, np.nan)
    z_smooth = np.where(combined_mask, z_smooth, np.nan)
    
    x_raw = np.where(combined_mask, x_raw, np.nan)
    y_raw = np.where(combined_mask, y_raw, np.nan)
    z_raw = np.where(combined_mask, z_raw, np.nan)
    
    v_x_smooth = np.where(combined_mask, v_x_smooth, np.nan)
    v_y_smooth = np.where(combined_mask, v_y_smooth, np.nan)
    v_z_smooth = np.where(combined_mask, v_z_smooth, np.nan)
    
    v_x_raw = np.where(combined_mask, v_x_raw, np.nan)
    v_y_raw = np.where(combined_mask, v_y_raw, np.nan)
    v_z_raw = np.where(combined_mask, v_z_raw, np.nan)

    V_resultant = np.where(combined_mask, V_resultant, np.nan)
    V_resultant_std = np.where(combined_mask, V_resultant_std, np.nan)
    #########
    x = np.array(x_smooth)
    """if there are no gaps greater than tp = 30 frames AND the trajectory 
    is longer then 10. save data !!
    """
    
    ########################### 
    # Check if partile is in equilibrium settling
    mask_depth = (z_smooth <= 0) & (z_smooth >= -20)

    z_interval = z_smooth[mask_depth]
    vz_interval = v_z_smooth[mask_depth]
    
    if len(z_interval) > 5:  # need enough points
        coeffs = np.polyfit(z_interval, vz_interval, 1)  # Linear fit
        velocity_gradient = coeffs[0]  # slope (dvz/dz)
    else:
        velocity_gradient = np.nan
    ############################
        
    # Check conditions for saving
    is_continuous = np.all(np.diff(tp) <= 30)
    depth_change = np.abs(z_smooth[~np.isnan(z_smooth)][-1] - z_smooth[~np.isnan(z_smooth)][0]) > 10
    in_bounds_x = np.nanmin(x_smooth) >= -4 and np.nanmax(x_smooth) <= 4
    in_bounds_y = np.nanmin(y_smooth) >= -4 and np.nanmax(y_smooth) <= 4

    if is_continuous and depth_change and in_bounds_x and in_bounds_y:
                                
        # fig, axes = plt.subplots(1, 4, figsize=(15, 8), sharey=True)
        
        # axes[0].scatter(y_smooth, z_smooth, color='red')
        # axes[0].scatter(x_smooth, z_smooth, color='red')
        # axes[0].set_xlabel('y ands z')
        # axes[0].set_ylabel('z')
        # axes[0].set_title(f'trajectory, {name}')
        # axes[0].set_ylim(-20, 0)
        # axes[0].set_xlim(-2, 2)
        
        # # Plot vx vs z
        # axes[1].scatter(v_x_smooth, z_smooth, color='pink')
        # axes[1].axvline(np.nanmean(v_x_smooth[1:]), color='red', linestyle='--',
        #             label=f"Velocity in X = {np.nanmean(v_x_smooth[1:]):.2f}, Std = {np.nanstd(v_x_smooth[1:]):.2f}")
        # axes[1].axvline(np.nanmean(v_x_raw[1:]), color='red', linestyle='--',
        #                 label=f"Velocity in X (raw) = {np.nanmean(v_x_raw[1:]):.2f}, Std = {np.nanstd(v_x_raw[1:]):.2f}")
        # axes[1].set_xlabel('v_x (cm/s)')
        # axes[1].set_ylabel('z')
        # axes[1].set_title('Velocity in X')
        # axes[1].set_xlim(-0.5, 0.5)
        # axes[1].legend()
    
        # # Plot vy vs z
        # axes[2].scatter(v_y_smooth, z_smooth, color='green')
        # axes[2].axvline(np.nanmean(v_y_smooth[1:]), color='red', linestyle='--',
        #            label=f"Velocity in Y = {np.nanmean(v_y_smooth[1:]):.2f}, Std = {np.nanstd(v_y_smooth[1:]):.2f}")
        # axes[2].axvline(np.nanmean(v_y_raw[1:]), color='red', linestyle='--',
        #                 label=f"Velocity in Y (raw) = {np.nanmean(v_y_raw[1:]):.2f}, Std = {np.nanstd(v_y_raw[1:]):.2f}")
        # axes[2].set_xlabel('v_y (cm/s)')
        # axes[2].set_title('Velocity in Y')
        # axes[2].set_xlim(-0.5, 0.5)
        # axes[2].legend()
    
        # # Plot vz vs z
        # axes[3].scatter(v_z_smooth, z_smooth, color='blue')
        # axes[3].axvline(np.nanmean(v_z_smooth[1:]), color='red', linestyle='--',
        #            label=f"Velocity in Z = {np.nanmean(v_z_smooth[1:]):.2f}, Std = {np.nanstd(v_z_smooth[1:]):.2f}")
        # axes[3].axvline(np.nanmean(v_z_raw[1:]), color='red', linestyle='--',
        #                 label=f"Velocity in Z (raw) = {np.nanmean(v_z_raw[1:]):.2f}, Std = {np.nanstd(v_z_raw[1:]):.2f}")
        # axes[3].set_xlabel('v_z (cm/s)')
        # axes[3].set_title('Velocity in Z')
        # axes[3].set_xlim(0, -3)
        # axes[3].legend()
    
        # plt.tight_layout()
        # plt.show()
        
    
        df = pd.DataFrame({
        'x_raw': x_raw,
        'y_raw': y_raw,
        'z_raw': z_raw,
        'x_smooth': x_smooth,
        'y_smooth': y_smooth,
        'z_smooth': z_smooth,
        'v_x_raw': v_x_raw,
        'v_y_raw': v_y_raw,
        'v_z_raw': v_z_raw,
        'v_x_smooth': v_x_smooth,
        'v_y_smooth': v_y_smooth,
        'v_z_smooth': v_z_smooth,
        'V_resultant':V_resultant,
        'V_resultant_std': V_resultant_std
        })
        
        df = df.dropna(how='all')
        
        for col in ['x_raw', 'y_raw', 'z_raw', 'x_smooth', 'y_smooth', 'z_smooth']:
            df[col] = df[col] - df[col].iloc[0]
        
        summary = {
            'mean_vx_smooth': abs(np.nanmean(v_x_smooth[1:])), 
            'std_vx_smooth': abs(np.nanstd(v_x_smooth[1:])),
            'mean_vy_smooth': abs(np.nanmean(v_y_smooth[1:])), 
            'std_vy_smooth': abs(np.nanstd(v_y_smooth[1:])),
            'mean_vz_smooth': abs(np.nanmean(v_z_smooth[1:])), 
            'std_vz_smooth': abs(np.nanstd(v_z_smooth[1:])),
            'mean_v_resultant': abs(np.nanmean(V_resultant[1:])), 
            'std_v_resultant': abs(np.nanstd(V_resultant[1:])),
            
            'mean_vx_raw': abs(np.nanmean(v_x_raw[1:])), 
            'std_vx_raw': abs(np.nanstd(v_x_raw[1:])),
            'mean_vy_raw': abs(np.nanmean(v_y_raw[1:])), 
            'std_vy_raw': abs(np.nanstd(v_y_raw[1:])),
            'mean_vz_raw': abs(np.nanmean(v_z_raw[1:])), 
            'std_vz_raw': abs(np.nanstd(v_z_raw[1:])),

            'v_z_smooth_full': v_z_smooth_full,
            'v_z_smooth_mag':abs(np.nanmean(v_z_smooth_mag)),
            'settling_gradient_vz': velocity_gradient
        }

        return df, summary

def batch_process_all(input_root):
    summary_data = []

    for subdir, _, files in os.walk(input_root):
        for file in files:
            if file.endswith('.xlsx'):
                filepath = os.path.join(subdir, file)
                name = subdir
                print(f"Processing:\n{filepath}")
                try:
                    data = pd.read_excel(filepath)
                    velocities, stats = calculate_velocities(data, name)
                    
                    particle_id_full = subdir[16:40]  # Adjust as necessary based on your requirement
                    particle_id = re.sub(r'(\.\S+)$', '', particle_id_full)
                    
                    stats['Particle_ID_repeat'] = particle_id_full
                    stats['Particle_ID'] = particle_id
                    
                    velocities.to_excel('003velocitycoords/' + particle_id_full + '.xlsx')

                    summary_data.append(stats)
                    

                except Exception as e:
                    print(f"Failed to process {filepath}: {e}")

    # Save all collected settling velocity stats to Excel
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel('004RESULTS/settling_velocity_summary.xlsx', index=False)
    
    plt.figure(figsize=(4,4))
    plt.scatter(abs(summary_df['mean_vz_smooth']), 
                abs(summary_df['v_z_smooth_full']))
    plt.xlim(0,4)
    plt.ylim(0,4)
    plt.plot([0, 4], [0, 4], 'k--', linewidth=1)  # black dashed line
    plt.xlabel('$w$ (cm/s)')
    plt.ylabel('$w_{full}$ (cm/s)')
    
    
    plt.figure(figsize=(4,4))
    plt.scatter(abs(summary_df['mean_vz_smooth']),
                abs(summary_df['v_z_smooth_mag']))
    plt.xlim(0,4)
    plt.ylim(0,4)
    plt.plot([0, 4], [0, 4], 'k--', linewidth=1)  # black dashed line
    plt.xlabel('$w$ (cm/s)')
    plt.ylabel('$w_{mag}$ (cm/s)')

    plt.figure(figsize=(4,4))
    plt.scatter(abs(summary_df['mean_vz_smooth']), 
                abs(summary_df['mean_vz_raw']))
    plt.xlim(0,4)
    plt.ylim(0,4)
    plt.plot([0, 4], [0, 4], 'k--', linewidth=1)  # black dashed line
    plt.xlabel('$w$ (cm/s)')
    plt.ylabel('$w_{raw}$ (cm/s)')   
    
    avg_diff = (abs(summary_df['mean_vz_smooth']) - abs(summary_df['mean_vz_raw'])).abs().mean()
    print(avg_diff)
    
    plt.figure(figsize=(4,4))
    plt.hist(abs(summary_df['settling_gradient_vz']))
    plt.xlabel('Settling gradient (-)')
    plt.ylabel('Count (-)')

    print(np.mean((abs(summary_df['settling_gradient_vz']))),
          np.std((abs(summary_df['settling_gradient_vz']))))

    print("Summary saved to 'settling_velocity_summary.xlsx'")

# Run batch process
batch_process_all(input_root='002mergedcoords')








