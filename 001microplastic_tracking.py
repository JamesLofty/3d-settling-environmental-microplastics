# -*- coding: utf-8 -*-
"""
Created on Wed Mar 12 09:24:01 2025

@author: Lofty
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
#%%
"""IMPORT VIDEO FILE"""

# file = 'VIDEOS/particle2_rep1/cam2.mp4'
# file = 'Hannah_videos/settling_video/PS_360_999_3/OBSBOT1-2025-03-12 15-45-15.mp4'
# file = 'Hannah_videos/settling_video/B2_52/OBSBOT1-2025-03-19 16-15-42.mp4'
# file = 'Hannah_videos/settling_video/G3_64/OBSBOT1-2025-03-21 16-46-03.mp4'
file = 'Hannah_videos/settling_video/B2_91/OBSBOT1-2025-03-21 11-53-23.mp4'
#%%
"""SET SOME PARAMETERS FOR BACKGROUND SUBTRACTION"""

clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))
bs = cv2.createBackgroundSubtractorKNN()

#%%
"""SET SOME DATAFRAMES"""

blob_detections = []
tp_list, xp_list, yp_list, area_list, angle_list, normalized_angle_list, aspect_list = [],[],[],[],[],[],[]
detections = []
aspect_list = []
plastic_corners_list = []

frame_ID_blobs = 0
previous_frame = None

########################################
"""LETS START THE CAMERA INITATION"""
#Open the file and capture frames
cap = cv2.VideoCapture(file)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image.")
        break

########################################
    frame_ID_blobs += 1
    print(frame_ID_blobs)
    
    # if 'cam2' in file:
    #     frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    # else:
    #     frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
########################################

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_clahe = clahe.apply(frame_gray)
    frame_blur = cv2.GaussianBlur(frame_clahe, (5,5), 1)
    
    prepared_frame = frame_blur
    
    fgmask = bs.apply(prepared_frame)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)

    dilate_kernel = np.ones((20, 20))
    dilute_frame = cv2.dilate(fgmask, dilate_kernel, iterations=1)

    # erosion_kernel = np.ones((10, 10))
    # erosion_frame = cv2.erode(dilute_frame, erosion_kernel, iterations=1)

    # Only take different areas that are different enough (>2 / 25q5)
    thresh_frame = cv2.threshold(src=dilute_frame, thresh=30, maxval=255, type=cv2.THRESH_BINARY)[1]

    # Find contours
    contours, _ = cv2.findContours(image=thresh_frame, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE)
    
    x_min, x_max = 100, 1700
    y_min, y_max = 100, 900

    # Draw boundary lines for the detection region
    cv2.line(frame, (x_min, y_min), (x_min, y_max), (0, 255, 0), 2)  # Left boundary (Green)
    cv2.line(frame, (x_max, y_min), (x_max, y_max), (0, 255, 0), 2)  # Right boundary (Green)
    cv2.line(frame, (x_min, y_min), (x_max, y_min), (0, 255, 0), 2)  # Top boundary (Green)
    cv2.line(frame, (x_min, y_max), (x_max, y_max), (0, 255, 0), 2)  # Bottom boundary (Green)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        (x, y, w, h) = cv2.boundingRect(contour)

        if 0 <= area <= 1200 and y_min <= y <= y_max and x_min <= x <= x_max:
        
          # save everything
          blob_detections.append([x, y, w, h])
          aspect = float(w) / h
          
          tp = frame_ID_blobs
          xp = np.mean(contour[:, 0], axis=0)[0]
          yp = np.mean(contour[:, 0], axis=0)[1]
          area = cv2.contourArea(contour)    
        
          tp_list.append(tp)
          xp_list.append(xp)
          yp_list.append(yp)
          area_list.append(area)
          aspect_list.append(aspect)
                
          cv2.rectangle(img=frame, pt1=(x, y), pt2=(x + w, y + h), color=(0, 255, 0), thickness=3)
    
    fgmask = cv2.resize(fgmask, (600, 400)) 
    prepared_frame = cv2.resize(prepared_frame, (600, 400)) 
    thresh_frame = cv2.resize(thresh_frame, (600, 400)) 
    frame = cv2.resize(frame, (600, 400)) 
    
    cv2.imshow('fgmask', fgmask)
    cv2.imshow('thres_frame', thresh_frame)
    cv2.imshow('prepared_frame', prepared_frame)
    cv2.imshow('frame', frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    
detected_blob_coords = pd.DataFrame({
    'tp': tp_list,
    'xp': xp_list,
    'yp': yp_list,
    'area': area_list,
    'aspect': aspect_list,
})


plt.figure()
plt.scatter(xp_list, yp_list)
plt.xlabel('x')
plt.ylabel('y')
plt.show()

# if 'cam1' in file:
#     detected_blob_coords.to_excel('001trackingcoords/cam1coords.xlsx')
# else:
#     detected_blob_coords.to_excel('001trackingcoords/cam2coords.xlsx')

folder = "001trackingcoords/"
filename = file[7:26]
filename = filename.replace('/', '_')
detected_blob_coords.to_excel(folder + filename + ".xlsx")

    
print("data saved!!!")