# -*- coding: utf-8 -*-
"""
Created on Wed Mar 12 09:43:54 2025

@author: Lofty
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.mixture import GaussianMixture as GMM
import os
from sklearn.cluster import OPTICS
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull
from matplotlib.widgets import RectangleSelector
from scipy.stats import zscore
from scipy.interpolate import SmoothBivariateSpline
from scipy.signal import savgol_filter



# file_cam1 = "001trackingcoords/particle1_rep1_cam1.xlsx"  # Update with the actual path
# file_cam1 = "001trackingcoords/B1_16/OBSBOT1-2025-03-13 17-56-10.xlsx"
file_cam1 = "001trackingcoords/B1_59/OBSBOT1-2025-03-19 10-41-27.xlsx"
# file_cam1 = "001trackingcoords/P2_38/OBSBOT1-2025-03-13 15-59-24.xlsx"
image_points_cam1_file = 'calibration/image_points_cam1.xlsx'

# file_cam2 = "001trackingcoords/particle1_rep1_cam2.xlsx" # Updat1e with the1 1actual path
# file_cam2= "001trackingcoords/B1_16/OBSBOT2-2025-03-13 17-56-10.xlsx"
file_cam2 = "001trackingcoords/B1_59/OBSBOT2-2025-03-19 10-41-27.xlsx"
# file_cam2 = "001trackingcoords/P2_38/OBSBOT2-2025-03-13 15-59-24.xlsx"
image_points_cam2_file = 'calibration/image_points_cam2.xlsx'

real_points = pd.read_excel('calibration/real_points_.xlsx').values

#%%

def rotate_to_align_motion(coords_df, downward=True):

    coords_df = coords_df.copy()
    corr = coords_df['xp'].corr(coords_df['tp'])  # Determine direction of motion
    
    if downward:
        if corr < 0:  # Motion is right → left, rotate 90° clockwise
            coords_df['xp'], coords_df['yp'] = coords_df['yp'], coords_df['xp']
        else:  # Motion is left → right, rotate 90° counter-clockwise
            coords_df['xp'], coords_df['yp'] = coords_df['yp'], coords_df['xp']

    # Now we check if there is an unintended upside-down effect and flip if necessary
    # If the motion should align downward, we ensure the correct direction of 'yp'
    if downward and coords_df['yp'].iloc[0] > coords_df['yp'].iloc[-1]:
        print("Flipping y-axis to correct upward/downward direction.")
        coords_df['yp'] = coords_df['yp'].max() - coords_df['yp']  # Flip to match downward
    
    return coords_df

def pixel_to_cm(file_coords, image_points_file, real_points):
    # Load camera coordinates and image points
    cam_coords = pd.read_excel(file_coords)
    
    plt.figure()
    plt.scatter(cam_coords['xp'], cam_coords['yp'] )
    plt.show()
    # ✅ Rotate if needed based on time
    cam_coords = rotate_to_align_motion(cam_coords)

    plt.figure()
    plt.scatter(cam_coords['xp'], cam_coords['yp'] )
    plt.show()

    cam_points = cam_coords[['xp', 'yp']].values
    image_points = pd.read_excel(image_points_file).values

    # Convert to float32
    cam_points = np.float32(cam_points)
    image_points = np.float32(image_points)
    real_points = np.float32(real_points)

    # Compute Homography matrix
    H, _ = cv2.findHomography(image_points, real_points)

    # Transform camera points to real-world coordinates
    real_world = cv2.perspectiveTransform(cam_points[None, :, :], H)[0]

    # Convert to DataFrame
    real_world_df = pd.DataFrame(real_world, columns=['real_x', 'real_y'])

    # Combine with original
    cam_coords = pd.concat([cam_coords, real_world_df], axis=1)

    return cam_coords

cam1_coords = pixel_to_cm(file_cam1, image_points_cam1_file, real_points)
cam2_coords = pixel_to_cm(file_cam2, image_points_cam2_file, real_points)

#%%

plt.figure()
plt.scatter(cam1_coords['real_x'], cam1_coords['real_y'])
plt.scatter(cam2_coords['real_x'], cam2_coords['real_y'])


#%%
def filter_tracking_data(coords, V1='area', V2='real_x'):
    
    plt.figure(figsize=(8, 5))
    plt.boxplot([coords[V1], coords[V2]], vert=False, patch_artist=True, labels=[V1, V2])
    plt.title(f"Box-and-Whisker Plot of {V1} (X-axis) to Identify Outliers")
    plt.xlabel(V1)
    plt.show()
    
    Q1_v1 = np.percentile(coords[V1], 25)  # 25th percentile (Q1)
    Q3_v1 = np.percentile(coords[V1], 75)  # 75th percentile (Q3)
    IQR_v1 = Q3_v1 - Q1_v1  # Interquartile Range (IQR)
    
    # Calculate the lower and upper bounds for outliers
    lower_bound_v1 = Q1_v1 - 1.5 * IQR_v1
    upper_bound_v1 = Q3_v1 + 1.5 * IQR_v1
    
    Q1_v2 = np.percentile(coords[V2], 25)  # 25th percentile (Q1)
    Q3_v2 = np.percentile(coords[V2], 75)  # 75th percentile (Q3)
    IQR_v2 = Q3_v2 - Q1_v2 # Interquartile Range (IQR)
    
    # Calculate the lower and upper bounds for outliers
    lower_bound_v2 = Q1_v2 - 1.5 * IQR_v2
    upper_bound_v2 = Q3_v2 + 1.5 * IQR_v2
    
    # Filter out values outside the IQR range
    filtered_coords = coords[(coords[V1] >= lower_bound_v1) & (coords[V1] <= upper_bound_v1) &
                             (coords[V2] >= lower_bound_v2) & (coords[V2] <= upper_bound_v2)].copy()
    # Visualization
    plt.figure(figsize=(8, 5))
    plt.scatter(coords[V1], coords[V2], color='red', alpha=0.3, label="Original Data")
    plt.scatter(filtered_coords[V1], filtered_coords[V2], color='blue', label="Filtered Data")
    plt.xlabel(V1)
    plt.ylabel(V2)
    plt.title("Filtered Tracking Data")
    plt.legend()
    plt.gca().invert_yaxis()  # Flip y-axis if needed
    plt.show()

    return filtered_coords

filtered_coords_cam1 = filter_tracking_data(cam1_coords)
filtered_coords_cam2 = filter_tracking_data(cam2_coords)


#%%
"""LETS MERGEEEE"""
data_coords = filtered_coords_cam1.merge(filtered_coords_cam2, on=['tp'], suffixes=('_cam1', '_cam2'))

"""LETS FIND X Y AND Z"""
data_coords_merged = pd.DataFrame({
    'x': data_coords['real_x_cam1'],
    'y': data_coords['real_x_cam2'],
    'z': ((data_coords['real_y_cam1'] + data_coords['real_y_cam2']) / 2),
    'tp': data_coords['tp'],
    'area_cam1': data_coords['area_cam1'],
    'area_cam2': data_coords['area_cam2'],
    'aspect_cam1': data_coords['aspect_cam1'],
    'aspect_cam2': data_coords['aspect_cam2'],
})

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot the 3D points
ax.scatter(data_coords_merged['x'], 
           data_coords_merged['y'], 
           data_coords_merged['z'],
           marker='o',
           c = "blue",
           alpha = 0.1)

# Adjust viewing angle (elevation, azimuth)
ax.view_init(elev=20, azim=45)  # Change elevation and azimuth as needed
ax.set_box_aspect(aspect=(1, 1, 2))

# Labels
ax.set_xlabel("X Axis (cm)")
ax.set_ylabel("Y Axis (cm)")
ax.set_zlabel("Z Axis (cm)")

plt.show()


#%%


def filter_tracking_data(coords, V1='x', V2='y', thres = 1.5):
    
    plt.figure(figsize=(8, 5))
    plt.boxplot([coords[V1], coords[V2]], vert=False, patch_artist=True, labels=[V1, V2])
    plt.title(f"Box-and-Whisker Plot of {V1} (X-axis) to Identify Outliers")
    plt.xlabel(V1)
    plt.show()
    
    Q1_v1 = np.percentile(coords[V1], 25)  # 25th percentile (Q1)
    Q3_v1 = np.percentile(coords[V1], 75)  # 75th percentile (Q3)
    IQR_v1 = Q3_v1 - Q1_v1  # Interquartile Range (IQR)
    
    # Calculate the lower and upper bounds for outliers
    lower_bound_v1 = Q1_v1 - thres * IQR_v1
    upper_bound_v1 = Q3_v1 + thres * IQR_v1
    
    Q1_v2 = np.percentile(coords[V2], 25)  # 25th percentile (Q1)
    Q3_v2 = np.percentile(coords[V2], 75)  # 75th percentile (Q3)
    IQR_v2 = Q3_v2 - Q1_v2 # Interquartile Range (IQR)
    
    # Calculate the lower and upper bounds for outliers
    lower_bound_v2 = Q1_v2 - thres * IQR_v2
    upper_bound_v2 = Q3_v2 + thres * IQR_v2
    

    # Filter out values outside the IQR range
    filtered_coords = coords[(coords[V1] >= lower_bound_v1) & (coords[V1] <= upper_bound_v1) &
                             (coords[V2] >= lower_bound_v2) & (coords[V2] <= upper_bound_v2) 
                             ].copy()
    
    # Visualization
    plt.figure(figsize=(8, 5))
    plt.scatter(coords[V1], coords[V2], color='red', alpha=0.3, label="Original Data")
    plt.scatter(filtered_coords[V1], filtered_coords[V2], color='blue', label="Filtered Data")
    plt.xlabel(V1)
    plt.ylabel(V2)
    plt.title("Filtered Tracking Data")
    plt.legend()
    plt.gca().invert_yaxis()  # Flip y-axis if needed
    plt.show()

    return filtered_coords

filtred_merged_coords = filter_tracking_data(data_coords_merged)

#%%
"""FINAL FILTER"""

# X_CUT_MIN, X_CUT_MAX = -2, 2
# Y_CUT_MIN, Y_CUT_MAX = -2, 2
# Z_CUT_MIN, Z_CUT_MAX = -100, 100

# filtred_merged_coords = data_coords_merged[
#     (data_coords_merged['x'].between(X_CUT_MIN, X_CUT_MAX)) &
#     (data_coords_merged['y'].between(Y_CUT_MIN, Y_CUT_MAX)) &
#     (data_coords_merged['z'].between(Z_CUT_MIN, Z_CUT_MAX))
# ]


#%%
"""LETS SMOOTHen THIS DATA"""

y_smooth =  savgol_filter(filtred_merged_coords['y'], window_length=100, polyorder=1)
x_smooth =  savgol_filter(filtred_merged_coords['x'], window_length=100, polyorder=1)
z_smooth =  savgol_filter(filtred_merged_coords['z'], window_length=100, polyorder=1)

data_smoothed = pd.DataFrame({
    'x': x_smooth,
    'y': y_smooth,
    'z': z_smooth,
    'tp': filtred_merged_coords['tp'],
    'area_cam1': filtred_merged_coords['area_cam1'],
    'area_cam2': filtred_merged_coords['area_cam2'],
    'aspect_cam1': filtred_merged_coords['aspect_cam1'],
    'aspect_cam2': filtred_merged_coords['aspect_cam2'],
})

"""LETS PLOT THE SMOOTH"""

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot the 3D points
ax.scatter(filtred_merged_coords['x'], 
           filtred_merged_coords['y'], 
           filtred_merged_coords['z'],
           marker='o',
           c = "blue",
           alpha = 0.1)

# Plot the 3D points
ax.scatter(data_smoothed['x'], 
           data_smoothed['y'], 
           filtred_merged_coords['z'],
           marker='o',
           c = 'red')

# Adjust viewing angle (elevation, azimuth)
ax.view_init(elev=20, azim=45)  # Change elevation and azimuth as needed
ax.set_box_aspect(aspect=(1, 1, 2))

# Labels
ax.set_xlabel("X Axis (cm)")
ax.set_ylabel("Y Axis (cm)")
ax.set_zlabel("Z Axis (cm)")
# ax.set_title("NOISY VS SMOOTH DATA")
ax.set_xlim(-1,1)
ax.set_ylim(-1,1)
# ax.set_zlim(-18,0)

plt.show()


# %%

"""Lets get everything to x = 0 and y = 0 at the start of the tracjectory"""

x_norm, y_norm, z_norm = [], [], []
tp_list_norm = []
area_cam1_list, area_cam2_list = [], []
aspect_cam1_list, aspect_cam2_list = [], []

# Normalize each row independently
for _, row in data_smoothed.iterrows():
    x_norm.append(row['x'] - data_smoothed['x'].iloc[0])
    y_norm.append(row['y'] - data_smoothed['y'].iloc[0])
    z_norm.append(row['z'] - data_smoothed['z'].max())  # Min of entire z column
    tp_list_norm.append(row['tp'] - data_smoothed['tp'].iloc[0])

    area_cam1_list.append(row['area_cam1'])
    area_cam2_list.append(row['area_cam2'])
    aspect_cam1_list.append(row['aspect_cam1'])
    aspect_cam2_list.append(row['aspect_cam2'])

# Create a normalized DataFrame
data_smoothed_normal = pd.DataFrame({
    'x': x_norm,
    'y': y_norm,
    'z': z_norm,
    'tp': tp_list_norm,
    'area_cam1': area_cam1_list,
    'area_cam2': area_cam2_list,
    'aspect_cam1': aspect_cam1_list,
    'aspect_cam2': aspect_cam2_list,
})

#%%
"""LETS PLOT IN 3D"""

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot the 3D points
ax.scatter(data_smoothed_normal['x'], 
           data_smoothed_normal['y'], 
           data_smoothed_normal['z'],
           # c = filtred_merged_coords_cluster['cluster_label'],
           marker='o')

# Adjust viewing angle (elevation, azimuth)
ax.view_init(elev=20, azim=45)  # Change elevation and azimuth as needed
ax.set_box_aspect(aspect=(1, 1, 2))

# Labels
ax.set_xlabel("X Axis (cm)")
ax.set_ylabel("Y Axis (cm)")
ax.set_zlabel("Z Axis (cm)")
ax.set_title("NORMALISED DATA")

ax.set_xlim(-1,1)
ax.set_ylim(-1,1)
ax.set_zlim(-18,0)

plt.show()

#%%
folder = "002mergedcoords/"
filename = file_cam2[18:32]
filename = filename.replace('/', '_')
data_smoothed_normal.to_excel(folder + filename + ".xlsx")

#%%








# v_z = np.diff(data_coords['yp_cam']) / (1 / 60) #VERTICAL VELOCITY
# print(np.median(v_z))




# def filterandcluster(coords, V1='x', V2='tp', n_components=2, random_state=7):
    
#     """
#    Parameters:
#        coords (dict): Dictionary containing coordinate data with keys V1 and V2.
#        V1 (str): First variable (default 'xp').
#        V2 (str): Second variable (default 'tp').
#        n_components (int): Number of clusters for Gaussian Mixture Model.
#        random_state (int): Random seed for reproducibility.
#    """

#     X = np.zeros([len(coords["y"]), 2])
#     X[:, 0] =  coords["x"]
#     X[:, 1] = coords["y"]
    
#     # gaussian mixture model clustering
#     gmm = GMM(n_components=n_components,covariance_type='full', random_state=7).fit(X)
#     labels_all_gmm = gmm.predict(X)
    
#     coords['cluster_label'] = labels_all_gmm
    
#     plt.figure()
#     plt.scatter(coords["x"], coords["y"], c=labels_all_gmm)
#     # plt.scatter(data_coords_merged["y"], data_coords_merged["z"], c=labels_all_gmm, label=("y vs z"))
#     plt.legend()
#     plt.title("clustered data with label")
#     plt.xlabel("x")
#     plt.ylabel("y")  
#     plt.show()

#     return coords

# filtred_merged_coords_cluster = filterandcluster(filtred_merged_coords)













# def filter_tracking_data(coords, V1='xp', V2='yp', x_threshold=100):
#     """
#     Filters erroneous tracking data based on movement constraints while maintaining the original DataFrame structure.
    
#     Parameters:
#         coords (pd.DataFrame): DataFrame containing coordinate data with columns V1 (x-axis) and V2 (y-axis).
#         V1 (str): Name of the x-coordinate column (default 'xp').
#         V2 (str): Name of the y-coordinate column (default 'yp').
#         x_threshold (float): Maximum allowed movement in the x-direction.
        
#     Returns:
#         pd.DataFrame: Filtered DataFrame with the same structure as the input.
#     """

#     x_vals = np.array(coords[V1])
#     y_vals = np.array(coords[V2])

#     # Compute frame-to-frame movement
#     dx = np.gradient(x_vals)  # Changes in x

#     # Filtering criteria
#     x_movement_ok = np.abs(dx) < x_threshold  # Keep if x-movement is small

#     # Apply filtering to maintain the DataFrame structure
#     filtered_coords = coords[x_movement_ok].copy()

#     # Visualization
#     plt.figure(figsize=(8, 5))
#     plt.scatter(coords[V1], coords[V2], color='red', alpha=0.3, label="Original Data")
#     plt.scatter(filtered_coords[V1], filtered_coords[V2], color='blue', label="Filtered Data")
#     plt.xlabel(V1)
#     plt.ylabel(V2)
#     plt.title("Filtered Tracking Data")
#     plt.legend()
#     plt.gca().invert_yaxis()  # Flip y-axis if needed
#     plt.show()

#     return filtered_coords

# Example usage
# filtered_coords_cam1 = filter_tracking_data(cam1_coords)
# filtered_coords_cam2 = filter_tracking_data(cam2_coords)





# def filter_by_distance(coords, V1='x', V2='y', distance_threshold=1):
#     """
#     Filters out points that are too far from the median position.
    
#     Parameters:
#         coords (dict): Dictionary containing coordinate data with keys V1 (x) and V2 (y).
#         V1 (str): Name of the x-coordinate variable (default 'xp').
#         V2 (str): Name of the y-coordinate variable (default 'yp').
#         distance_threshold (float): Maximum allowed distance from the median.
        
#     Returns:
#         dict: Filtered coordinate data.
#     """

#     x_vals = np.array(coords[V1])
#     y_vals = np.array(coords[V2])
#     points = np.column_stack((x_vals, y_vals))

#     # Compute the median position (assumed correct region center)
#     median_x = np.median(x_vals)
#     median_y = np.median(y_vals)

#     # Compute distance from median
#     distances = np.sqrt((x_vals - median_x) ** 2 + (y_vals - median_y) ** 2)

#     # Keep only points within the threshold
#     valid_mask = distances < distance_threshold

#     # Filtered data
#     filtered_coords = {
#         V1: x_vals[valid_mask],
#         V2: y_vals[valid_mask]
#     }

#     # Visualization
#     plt.figure(figsize=(8, 5))
#     plt.scatter(x_vals, y_vals, color='red', alpha=0.3, label="Original Data")
#     plt.scatter(filtered_coords[V1], filtered_coords[V2], color='blue', label="Filtered Data")
#     plt.scatter(median_x, median_y, color='green', marker='x', s=100, label="Median Position")
#     plt.xlabel(V1)
#     plt.ylabel(V2)
#     plt.title("Filtered Tracking Data (Distance-Based)")
#     plt.legend()
#     plt.gca().invert_yaxis()  # Flip y-axis if needed
#     plt.show()

#     return filtered_coords


# filter_by_distance(data_coords_merged)
# # filter_by_distance(cam2_coords)



# X_CUT_MIN, X_CUT_MAX = 1, 2.5
# Y_CUT_MIN, Y_CUT_MAX = 0.5, 1
# Z_CUT_MIN, Z_CUT_MAX = -100, 100

# data_coords_merged = data_coords_merged[
#     (data_coords_merged['x'].between(X_CUT_MIN, X_CUT_MAX)) &
#     (data_coords_merged['y'].between(Y_CUT_MIN, Y_CUT_MAX)) &
#     (data_coords_merged['z'].between(Z_CUT_MIN, Z_CUT_MAX))
# ]



# def filterandcluster(coords, V1='x', V2='tp', n_components=2, random_state=7):
    
#     """
#    Rotates data, applies Gaussian Mixture Model clustering, and visualizes the results.

#    Parameters:
#        coords (dict): Dictionary containing coordinate data with keys V1 and V2.
#        V1 (str): First variable (default 'xp').
#        V2 (str): Second variable (default 'tp').
#        n_components (int): Number of clusters for Gaussian Mixture Model.
#        random_state (int): Random seed for reproducibility.
#    """

#     # Delta_V1 = np.gradient(coords[V1])
#     # Delta_V2 = np.gradient(coords[V2])
#     # # Compute rotation angle
#     # theta = -np.arctan2(np.mean(Delta_V1), np.mean(Delta_V2))
#     # # We rotate against the angle.
#     # theta = -theta
#     # # Rotation matrix
#     # R = np.zeros([2, 2])
#     # R[0, 0] = np.cos(theta)
#     # R[0, 1] = -np.sin(theta)
#     # R[1, 0] = np.sin(theta)
#     # R[1, 1] = np.cos(theta)
#     # # Create vector to be rotated
#     # vec_V1_V2 = np.asarray([coords[V1], coords[V2]])
#     # # product of two arrays (rotation matrix and data vector)
#     # ptxstar = np.dot(R, vec_V1_V2)
#     # # re define V1 and V2
#     # V1x = ptxstar[0, :]
#     # V2x = ptxstar[1, :]

#     # plt.figure()
#     # plt.scatter(V2x, V1x)
#     # plt.title("clustered data with rotation")
#     # plt.xlabel(V2)
#     # plt.ylabel(V1)  
#     # plt.show()
    
#     X = np.zeros([len(coords["y"]), 2])
#     X[:, 0] =  coords["x"]
#     X[:, 1] = coords["y"]
    
#     # gaussian mixture model clustering
#     gmm = GMM(n_components=n_components,covariance_type='full', random_state=7).fit(X)
#     labels_all_gmm = gmm.predict(X)

#     # plt.figure()
#     # plt.scatter(V2x, V1x, c=labels_all_gmm)
#     # plt.title("clustered data with rotation")
#     # plt.legend()
#     # plt.xlabel(V2)
#     # plt.ylabel(V1)  
#     # plt.show()
    
#     plt.figure()
#     plt.scatter(coords["x"], coords["y"], c=labels_all_gmm)
#     # plt.scatter(data_coords_merged["y"], data_coords_merged["z"], c=labels_all_gmm, label=("y vs z"))
#     plt.legend()
#     plt.title("clustered data with label")
#     plt.xlabel("x")
#     plt.ylabel("y")  
#     plt.show()

#     return coords

# filterandcluster(data_coords_merged)









