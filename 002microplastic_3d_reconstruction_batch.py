# -*- coding: utf-8 -*-
"""
Created on Fri May 30 14:30:39 2025

@author: Lofty
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import cv2
from statsmodels.nonparametric.smoothers_lowess import lowess


def rotate_to_align_motion(coords_df, downward=True):
    coords_df = coords_df.copy()
    corr = coords_df['xp'].corr(coords_df['tp'])
    
    if downward:
        if corr < 0:
            coords_df['xp'], coords_df['yp'] = coords_df['yp'], coords_df['xp']
        else:
            coords_df['xp'], coords_df['yp'] = coords_df['yp'], coords_df['xp']

    if downward and coords_df['yp'].iloc[0] > coords_df['yp'].iloc[-1]:
        coords_df['yp'] = coords_df['yp'].max() - coords_df['yp']
    
    return coords_df

def pixel_to_cm(file_coords, image_points_file, real_points):
    cam_coords = pd.read_excel(file_coords)

    cam_coords = rotate_to_align_motion(cam_coords)

    cam_points = np.float32(cam_coords[['xp', 'yp']].values)
    image_points = np.float32(pd.read_excel(image_points_file).values)
    real_points = np.float32(real_points)

    H, _ = cv2.findHomography(image_points, real_points)
    real_world = cv2.perspectiveTransform(cam_points[None, :, :], H)[0]
    real_world_df = pd.DataFrame(real_world, columns=['real_x', 'real_y'])

    return pd.concat([cam_coords, real_world_df], axis=1)

def filter_tracking_data(coords, V1='real_x', V2='area', V3 = 'real_y', thres=1.5):
    
   
    Q1_v1, Q3_v1 = np.percentile(coords[V1], [25, 75])
    IQR_v1 = Q3_v1 - Q1_v1
    Q1_v2, Q3_v2 = np.percentile(coords[V2], [25, 75])
    IQR_v2 = Q3_v2 - Q1_v2

    filtered_coords = coords[
        (coords[V1] >= Q1_v1 - thres * IQR_v1) & (coords[V1] <= Q3_v1 + thres * IQR_v1) &
        (coords[V2] >= Q1_v2 - thres * IQR_v2) & (coords[V2] <= Q3_v2 + thres * IQR_v2)
    ].copy()
    
    
    return filtered_coords

def filter_tracking_data_2(coords, V1 = "x", V2 = "y", V3 = "z", thres=1.5):
    """
    The reason why this does not work effectively is because some errous
    points are next to eachother in between simialr frames, therefore their
    veloccities do not chnage much between frames
    """
 
    ######
    threshold = 1.5 

    diff_x = np.diff(coords[V1])
    diff_y = np.diff(coords[V2])
    diff_z = np.diff(coords[V3])
    spikes = np.where((np.abs(diff_x) > threshold) | (np.abs(diff_y) > threshold) | (np.abs(diff_z) > threshold))[0]  # Find indices of spikes
    
    plt.figure()
    plt.plot(coords[V1], coords[V2], label='Original Data', color='blue')
    plt.scatter(coords[V1][spikes], coords[V2][spikes], color='red', label='Spikes', zorder=5)
    plt.show()

    filtered_coords = coords.drop(coords.index[spikes])
    
    return filtered_coords
 
def smooth_and_normalize(data, name):
    
    """Here we have tried" 
    savgol_filter  savgol_filter
    rolling aveage
    np.convolv
    
    Lowess seems to be the best for irregular x values
    """
    
    x = np.arange(len(data['x']))
    y = np.arange(len(data['y']))
    z = np.arange(len(data['z']))
    
    x_smooth = lowess(data['x'], x, frac=0.2)[:, 1]
    y_smooth = lowess(data['y'], y, frac=0.2)[:, 1]
    z_smooth = lowess(data['z'], z, frac=0.2)[:, 1]

    plt.figure(figsize=(8, 6))
    ax = plt.axes(projection='3d')
    ax.scatter(data['x'], data['y'], data['z'], c='blue', alpha=0.1)
    ax.scatter(x_smooth, y_smooth, data['z'], c='red', alpha=0.1)
    ax.set_title(f"Unfiltered vs filtered+smooth Trajectory - {name}")
    ax.view_init(elev=20, azim=45)  # Change elevation and azimuth as needed
    ax.set_box_aspect(aspect=(1, 1, 2))
    # ax.set_xlim(-3,3)
    # ax.set_ylim(-3,3)
    ax.set_zlim(10,30)
    plt.show()

    x_smooth_norm = x_smooth - x_smooth[0]
    y_smooth_norm = y_smooth - y_smooth[0]
    z_smooth_norm = z_smooth - z_smooth.max()
    x_raw_norm = data['x'] - data['x'][0]
    y_raw_norm = data['y'] - data['y'][0]
    z_raw_norm = data['z'] - data['z'].max()
    tp_norm = data['tp'] - data['tp'].iloc[0]

    data_norm = pd.DataFrame({
    'x_smooth': x_smooth_norm,
    'y_smooth': y_smooth_norm,
    'z_smooth': z_smooth_norm,
    'x_raw': x_raw_norm,
    'y_raw': y_raw_norm,
    'z_raw': z_raw_norm,
    'tp': tp_norm,
    'area_cam1': data['area_cam1'],
    'area_cam2': data['area_cam2'],
    'aspect_cam1': data['aspect_cam1'],
    'aspect_cam2': data['aspect_cam2'],
})


    return data_norm

def process_pair(file_cam1, file_cam2, img_cam1, img_cam2, real_points, name):
    cam1 = pixel_to_cm(file_cam1, img_cam1, real_points)
    cam2 = pixel_to_cm(file_cam2, img_cam2, real_points)
    
    # merged_dummy = cam1.merge(cam2, on='tp', suffixes=('_cam1', '_cam2'))
    
    """FILTER DATA THE FIRST TIME"""
    cam1 = filter_tracking_data(cam1)
    cam2 = filter_tracking_data(cam2)

    merged = cam1.merge(cam2, on='tp', suffixes=('_cam1', '_cam2'))

    coords = pd.DataFrame({
        'x': merged['real_x_cam1'],
        'y': merged['real_x_cam2'],
        'z': (merged['real_y_cam1'] + merged['real_y_cam2']) / 2,
        'tp': merged['tp'],
        'area_cam1': merged['area_cam1'],
        'area_cam2': merged['area_cam2'],
        'aspect_cam1': merged['aspect_cam1'],
        'aspect_cam2': merged['aspect_cam2'],
    })
    
    
    """FILTER DATA THE SECOND TIME"""
    coords = filter_tracking_data_2(coords)
    
    return smooth_and_normalize(coords, name)

def batch_process_all(calib_folder, input_root, output_folder):
    real_points = pd.read_excel(os.path.join(calib_folder, 'real_points_.xlsx')).values
    img_cam1 = os.path.join(calib_folder, 'image_points_cam1.xlsx')
    img_cam2 = os.path.join(calib_folder, 'image_points_cam2.xlsx')

    for subdir, _, files in os.walk(input_root):
        cam1_file, cam2_file = None, None
        name = subdir
        for file in files:
            if file.endswith('.xlsx') and 'OBSBOT1' in file:
                cam1_file = os.path.join(subdir, file)
                # print(cam1_file)
            elif file.endswith('.xlsx') and 'OBSBOT2' in file:
                cam2_file = os.path.join(subdir, file)
                # print(cam2_file)
                
        if cam1_file and cam2_file:
            print(f"Processing:\n{cam1_file}\n{cam2_file}")
            try:
                # PROCESS DATA
                data = process_pair(cam1_file, cam2_file, img_cam1, img_cam2, real_points, name)

                # Determine relative subfolder path
                rel_subfolder = os.path.relpath(subdir, input_root)
                output_subfolder = os.path.join(output_folder, rel_subfolder)
                os.makedirs(output_subfolder, exist_ok=True)

                # Create filename and save
                filebase = os.path.basename(cam2_file).replace('/', '_')
                filename = f"{filebase}"
                out_path = os.path.join(output_subfolder, filename)
                data.to_excel(out_path)
                print(f"Saved to {out_path}")

            except Exception as e:
                print(f"Failed to process {subdir}: {e}")

# Run batch process
batch_process_all(
    calib_folder='calibration',
    input_root='001trackingcoords',
    output_folder='002mergedcoords'
)