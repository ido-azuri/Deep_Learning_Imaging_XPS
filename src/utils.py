#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  7 09:19:13 2026

@author: ido
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

# MinMax normalization
def normalize_data(data_in):
    '''
    data_in - input images
    return nor_data which is the normalized images
    '''
    mins = np.min(data_in, axis=(1, 2))
    maxes = np.max(data_in, axis=(1, 2))
    nor_data = []
    for img, min_val, max_val in zip(data_in, mins, maxes):
        nor_img = (img - min_val) / (max_val - min_val)
        nor_data.append(nor_img)
    nor_data = np.array(nor_data)
    return nor_data

# Resizing with bicubic interpolation
def resize_data(data_in, dsize_out=(256, 256)):
    '''
    data_in - input images
    dsize_output - resizing images size
    retrun the resized image with clip between 0 to 1
    '''
    img_resize = []
    for img in data_in:
        img_resize_ = cv2.resize(img,
                                 dsize=dsize_out,
                                 interpolation=cv2.INTER_CUBIC)
        max_val_resize = np.max(img_resize_)
        min_val_resize = np.min(img_resize_)
        if min_val_resize < 0 or max_val_resize > 1:
            print('CLIPPING IS USEFULL', min_val_resize, max_val_resize)
        img_resize_ = img_resize_.clip(0, 1)
        img_resize.append(img_resize_)
    return np.array(img_resize)

# Plotting
def plot_pair(imgs1, imgs2, titles, with_color_bar):
    '''
    -Getting image pairs imgs1 and imgs2 to plot
    -titles is a list of two titles
    -with_color_bar is True (with a colorbar) or False (without a colorbar) 
    '''
    for img1, img2 in zip(imgs1, imgs2):
        plt.figure(dpi=180)
        plt.subplot(1, 2, 1)
        plt.imshow(img1)
        if with_color_bar:
            plt.colorbar()
        plt.title(titles[0])
        plt.subplot(1, 2, 2)
        plt.imshow(img2)
        if with_color_bar:
            plt.colorbar()
        plt.title(titles[1])
        plt.show()
    print('\n\n\n')
