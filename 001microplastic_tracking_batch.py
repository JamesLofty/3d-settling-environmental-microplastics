# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 17:57:03 2025

@author: Lofty
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# Function to process a video
def process_video(file, input_root_folder, output_root_folder):
    cap = cv2.VideoCapture(file)
    
    # Background subtraction setup
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8)) #PREVIOUSLY 0.5
    bs = cv2.createBackgroundSubtractorKNN()
    
    frame_ID_blobs = 0
    tp_list, xp_list, yp_list, area_list, aspect_list = [], [], [], [], []

    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"Finished processing {file}")
            break

        frame_ID_blobs += 1
        # print(f"{frame_ID_blobs}")

        # Rotate based on camera type
        # if 'OBSBOT1' in file:
        #     frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        # else:
        #     frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # Preprocess frame
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_clahe = clahe.apply(frame_gray)
        frame_blur = cv2.GaussianBlur(frame_clahe, (5,5), 1)
        prepared_frame = frame_blur
        fgmask = bs.apply(prepared_frame)

        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
        dilate_kernel = np.ones((20, 20))
        dilute_frame = cv2.dilate(fgmask, dilate_kernel, iterations=1)
        thresh_frame = cv2.threshold(dilute_frame, 1, 255, cv2.THRESH_BINARY)[1]

        # Find contours
        contours, _ = cv2.findContours(thresh_frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Define region of interest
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
                aspect = float(w) / h
                tp = frame_ID_blobs
                xp = np.mean(contour[:, 0], axis=0)[0]
                yp = np.mean(contour[:, 0], axis=0)[1]

                tp_list.append(tp)
                xp_list.append(xp)
                yp_list.append(yp)
                area_list.append(area)
                aspect_list.append(aspect)
                
                cv2.rectangle(img=frame, pt1=(x, y), pt2=(x + w, y + h), color=(0, 255, 0), thickness=3)

        # Display frame (optional)
        # cv2.imshow('frame', cv2.resize(frame, (600, 400)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save results
    detected_blob_coords = pd.DataFrame({
        'tp': tp_list,
        'xp': xp_list,
        'yp': yp_list,
        'area': area_list,
        'aspect': aspect_list,
    })

     # ---------------- Path Variables ----------------

    # Full input file path
    full_input_file = file
    print(f"\n📁 Full input file path: {full_input_file}")

    # Root input folder (e.g., "Hannah_videos/settling_video/")
    print(f"📂 Input root folder: {input_root_folder}")

    # Relative folder path (e.g., "folder001")
    relative_folder_path = os.path.relpath(os.path.dirname(full_input_file), input_root_folder)
    print(f"📁 Relative folder path: {relative_folder_path}")

    # Just the last folder name (e.g., "folder001")
    output_folder_name = os.path.basename(relative_folder_path)
    print(f"📁 Output folder name: {output_folder_name}")

    # Output folder: e.g., "001trackingcoords/folder001"
    output_subfolder = os.path.join(output_root_folder, output_folder_name)
    print(f"📁 Full output folder path: {output_subfolder}")

    os.makedirs(output_subfolder, exist_ok=True)

    # Filename without extension: e.g., "cam1"
    video_basename = os.path.splitext(os.path.basename(full_input_file))[0]
    print(f"📄 Video filename without extension: {video_basename}")

    # Final output file path: e.g., "001trackingcoords/folder001/cam1.xlsx"
    output_file = os.path.join(output_subfolder, video_basename + ".xlsx")
    print(f"✅ Final output file path: {output_file}\n")

    # Save Excel file
    detected_blob_coords.to_excel(output_file)
    print(f"📊 Data saved: {output_file}")

    print(f"Data saved: {output_file}")

# Main loop to process multiple folders
input_root_folder = "Hannah_videos/settling_video/"
output_root_folder = "001trackingcoords/"
os.makedirs(output_root_folder, exist_ok=True)

for subdir, _, files in os.walk(input_root_folder):
    for file in files:
        if file.endswith(".mp4"):
            video_path = os.path.join(subdir, file)
            process_video(video_path, input_root_folder, output_root_folder)

print("All videos processed!")
