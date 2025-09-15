# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 10:53:54 2025

@author: Lofty
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Image with the ruler
image = cv2.imread("calibration2.png")
height, width, channels = image.shape
center_x = width // 2
center_y = height // 2
cv2.circle(image, (center_x, center_y), 20, (0, 255, 0), 2)

# print(height, width, channels)
clicked_points = []

# Function to capture mouse clicks and store coordinates
def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:  # Left mouse button click
        clicked_points.append((x, y))  # Append the coordinates
        print(f"Point stored: ({x}, {y})")
        
        
        
        # Draw a red circle at the clicked point
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Calibration Image", image)

# Show the image and set the mouse callback function
cv2.namedWindow("Calibration Image",cv2.WINDOW_NORMAL)
cv2.resizeWindow('Calibration Image', 600,600)
cv2.imshow("Calibration Image", image)
cv2.setMouseCallback("Calibration Image", click_event)

# Wait indefinitely until a key is pressed
cv2.waitKey(0)
cv2.destroyAllWindows()

image_points = np.array(clicked_points, dtype=np.float32)

flattened_points = image_points.flatten()
df = pd.DataFrame(flattened_points.reshape(-1, 2), columns=['x', 'y'])

# Save to Excel
# file_path = 'image_points_cam2.xlsx'
# df.to_excel(file_path, index=False)

