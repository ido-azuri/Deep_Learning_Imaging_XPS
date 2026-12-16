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

# MinMax normalization returning Min Max Values for inverse trasnform
def normalize_data_return_min_max(data_in):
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
    return nor_data, mins, maxes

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

def intensity_analysis(data_hr_raw, model_estim_images, mins_hr, maxes_hr, lb):
    '''
    Parameters
    ----------
    data_hr_raw : float in a numpy array form (N, y, x)
        HR raw images - not normalized.
    model_estim_images : float in a numpy array form (N, y, x)
        estimated images by the model.
    mins_hr : numpy array of floats
        Minimum values of not normalized HR raw images.
    maxes_hr : numpy array of floats
        Maximum values of not normalized HR raw images.
    lb : numpy array of labels
        Labels of elements.

    Returns
    -------
    None. Analysis and plotting

    '''
    # Store the inverse transform reconstruction images
    model_images_inv = []

    # Store minimum and maximum values of the inverse transform reconstruction images for comparison
    mins_inv = []
    maxes_inv = []
    print(mins_hr.shape)
    if len(mins_hr.shape) == 1:
        mins_hr_plot = mins_hr
        maxes_hr_plot = maxes_hr
    if len(mins_hr.shape) == 2:
        mins_hr_plot = mins_hr.copy()
        mins_hr_plot = mins_hr_plot[1, :]
        maxes_hr_plot = maxes_hr.copy()
        maxes_hr_plot = maxes_hr_plot[1, :]

        mins_hr = mins_hr[0, :]
        maxes_hr = maxes_hr[0, :]
        
    for idx_img, img_model in enumerate(model_estim_images):
        # Inverse transform of the reconsturcted images
        img_model_inv = img_model * (maxes_hr[idx_img] - mins_hr[idx_img]) + mins_hr[idx_img]
        model_images_inv.append(img_model_inv)
        mins_inv.append(img_model_inv.min())
        maxes_inv.append(img_model_inv.max())
    model_images_inv = np.array(model_images_inv)

    if len(lb) == 8:
        idx_initial = 1
    else:
        idx_initial = 0
    for idx_img in range(idx_initial, model_images_inv.shape[0]):
        cmap='turbo'
        plt.figure(dpi=300, figsize=[8.5, 3])
        plt.subplot(1, 3, 1)
        plt.imshow(data_hr_raw[idx_img], cmap=cmap)
        plt.title('GT HR - ' + lb[idx_img], fontsize=7)
        plt.colorbar(shrink=0.675, aspect=12,
                     ticks=[mins_hr_plot[idx_img], maxes_hr_plot[idx_img]])
                
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(model_images_inv[idx_img], cmap=cmap)
        plt.title('Reconstructed HR- ' + lb[idx_img], fontsize=7)
        plt.colorbar(shrink=0.675, aspect=12,
                     ticks=[mins_inv[idx_img], maxes_inv[idx_img]])

            
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.hist(data_hr_raw[idx_img].ravel(), bins=90, alpha=0.7, color='green')
        plt.hist(model_images_inv[idx_img].ravel(), bins=90, alpha=0.7, color='tomato')
        plt.title('Intensity Distributions\nRaw Values', fontsize=8)
        plt.legend(['GT HR', 'Reconstructed HR'], fontsize=4)
        plt.yticks([], [])
        plt.xlabel('Intensity Values', fontsize=6)
        plt.xticks(fontsize=6)
        ax = plt.gca()
        ax.set_box_aspect(0.7)

        plt.show()

    # Comparison of raw and reconstructed maximum intensity values
    _, ax = plt.subplots(dpi=300)
    for idx_val in range(idx_initial, maxes_hr.shape[0]):
        plt.plot([1 , 2], [maxes_hr_plot[idx_val], maxes_inv[idx_val]],
                 #color='purple',
                 linewidth=1,
                 linestyle='--',
                 marker='o',
                 markerfacecolor='none',
                 #markeredgecolor='purple',
                 alpha=0.7,
                 zorder=3)
    plt.ylabel('Maximum Intensity Value')
    if len(lb) == 8:
        plt.legend(lb[idx_initial:])

    medianprops={'color': 'blue', 'linewidth': 1}

    bplot = ax.boxplot([maxes_hr, maxes_inv],
                       showfliers=False,
                       patch_artist=True,
                       medianprops=medianprops)
    for patch, color in zip(bplot['boxes'], [(0, 0.5, 0, 0.7), (1.0, 0.388, 0.278, 0.7)]):
        patch.set_facecolor(color)
    plt.xticks(ticks=[1, 2], labels=['GT HR', 'Reconstructed HR'])
    plt.show()
    
    rmse = np.sqrt(np.sum((maxes_hr_plot - maxes_inv) ** 2) / len(maxes_hr_plot))
    print('RMSE (MAXES): ', rmse)