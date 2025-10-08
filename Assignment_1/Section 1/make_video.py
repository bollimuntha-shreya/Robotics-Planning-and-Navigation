import matplotlib.pyplot as plt
import math
import random
import numpy as np
from matplotlib.lines import Line2D
import itertools
import os
import cv2

## Helper function to generate video from individual frames.
def frames_to_video(input_path, output_path, fps):
    '''
        Function to Concatenate given frames and fps into a video file.
        Input Arguments
        input_path  : Path to the input directory containing input frames
        output_path : Path to the output directory containing the video file
        fps         : Frames per Second of the output video
        Return
        Boolean     : True is Video written successfully, False if writing is not successful.
    '''
    image_files = [file for file in os.listdir(input_path) if file.endswith('.png') or file.endswith('jpg')]
    image_files.sort()

    frames = []

    for file in image_files:
        f = os.path.join(input_path, file)
        frame = cv2.imread(f)
        height, width, channels = frame.shape
        size = (width, height)
        frames.append(frame)

    video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'DIVX'), fps, size)

    for frame in frames:
        video_writer.write(frame)

    video_writer.release()
    return True

frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_1/holonomic_wheel_frames","./assignment-1-dual-arm-main/Section 1/results_1/holonomic_wheel_trajectory.mp4", 25)
frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_1/holonomic_center_frames","./assignment-1-dual-arm-main/Section 1/results_1/holonomic_center_trajectory.mp4", 15)
frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_1/nonholonomic_wheel_frames","./assignment-1-dual-arm-main/Section 1/results_1/nonholonomic_wheel_trajectory.mp4", 25)
frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_1/nonholonomic_center_frames","./assignment-1-dual-arm-main/Section 1/results_1/nonholonomic_center_trajectory.mp4", 25)

frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_2/holonomic_wheel_frames","./assignment-1-dual-arm-main/Section 1/results_2/holonomic_wheel_trajectory.mp4", 25)
frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_2/holonomic_center_frames","./assignment-1-dual-arm-main/Section 1/results_2/holonomic_center_trajectory.mp4", 25)
frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_2/nonholonomic_wheel_frames","./assignment-1-dual-arm-main/Section 1/results_2/nonholonomic_wheel_trajectory.mp4", 25)
frames_to_video("/home/bollimuntha/Desktop/IIITH/Semester 8/RPN/Assignment_1/assignment-1-dual-arm-main/Section 1/results_2/nonholonomic_center_frames","./assignment-1-dual-arm-main/Section 1/results_2/nonholonomic_center_trajectory.mp4", 25)


