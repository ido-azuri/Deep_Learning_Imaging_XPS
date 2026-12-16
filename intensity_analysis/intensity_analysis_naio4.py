#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 28 19:02:49 2025

@author: ido
"""

# Importing packages
import pickle

import numpy as np
import matplotlib.pyplot as plt

import cv2

import torch
import torch.nn.functional as F
from torch import nn, optim

from torch.utils.data import TensorDataset

from utils import normalize_data, resize_data, plot_pair
from utils import normalize_data_return_min_max, intensity_analysis

from models import EncoderDecoderWithSkipConnectionsHeavy

#%%

# Configuration Settings Parameters
# Originally, that study examined a few approaches,
# Including gold data set, and more data arrangement settings, modelling, and approaches.
# This is the final set of setting parameters,
# for the supplied code to work represents the reported results.
# Keep it like that.
axis_images_or_channels = 0
resize_to_upscale = True
to_include_gold = False
channel_to_vis = 0
in_channel = 1

# To plot to the console more information during the run set it to True
to_plot = True

# Chose light or heavy model. For heavy model use False
light_model = False

if light_model == True:
    model_suffix = 'light'
else:
    model_suffix = 'heavy'

# Mode for upsampling
inter_mode = 'bicubic'

# Color map for figures
cmap = 'turbo'

#%%

# Initiating GPU if it exists
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%

# NaIO4, 11 image pairs for Na, I and O
loading_path = '../datasets/NaIO4/'

img_na_short_load = pickle.load(open(loading_path + 'Na_64_short.pkl', 'rb'))
img_na_long_load = pickle.load(open(loading_path + 'Na_256_long.pkl', 'rb'))

na_srtring = ['Na'] * img_na_short_load.shape[0]

img_i_short_load = pickle.load(open(loading_path + 'I_64_short.pkl', 'rb'))
img_i_long_load = pickle.load(open(loading_path + 'I_256_long.pkl', 'rb'))

i_srtring = ['I'] * img_i_short_load.shape[0]

img_o_short_load = pickle.load(open(loading_path + 'O_64_short.pkl', 'rb'))
img_o_long_load = pickle.load(open(loading_path + 'O_256_long.pkl', 'rb'))

o_srtring = ['O'] * img_o_short_load.shape[0]

strings_elements_val_unseen = na_srtring + i_srtring + o_srtring

#%%

# Loading NaIO4 dataset
data_lr_na = img_na_short_load.copy()
data_hr_na = img_na_long_load.copy()

data_lr_i = img_i_short_load.copy()
data_hr_i = img_i_long_load.copy()

data_lr_o = img_o_short_load.copy()
data_hr_o = img_o_long_load.copy()

#%%

# Normalizing
# For HR images, returning also the min max value for inverse transformation later
# of reconstruction normalized images.
# It will be used for intensity analysis of raw and reconstruction images.
data_lr_na_nor = normalize_data(data_lr_na)
data_hr_na_nor, mins_hr_na, maxes_hr_na = normalize_data_return_min_max(data_hr_na)

data_lr_i_nor = normalize_data(data_lr_i)
data_hr_i_nor, mins_hr_i, maxes_hr_i = normalize_data_return_min_max(data_hr_i)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor, mins_hr_o, maxes_hr_o = normalize_data_return_min_max(data_hr_o)

#%%

# Resizing
data_lr_na_nor_resize = resize_data(data_lr_na_nor, (256, 256))
data_lr_i_nor_resize = resize_data(data_lr_i_nor, (256, 256))
data_lr_o_nor_resize = resize_data(data_lr_o_nor, (256, 256))

#%%

# Plotting
if to_plot:
    plot_pair(imgs1=data_lr_na_nor_resize,
              imgs2=data_hr_na_nor,
              titles=['Na - LR, NOR, Resize', 'Na - HR, NOR'],
              with_color_bar=True)

    plot_pair(imgs1=data_lr_i_nor_resize,
              imgs2=data_hr_i_nor,
              titles=['I - LR, NOR, Resize', 'I - HR, NOR'],
              with_color_bar=True)

    plot_pair(imgs1=data_lr_o_nor_resize,
              imgs2=data_hr_o_nor,
              titles=['O - LR, NOR, Resize', 'O - HR, NOR'],
              with_color_bar=True)

# Preparing it with the correct channel axes needs for the deep learning modeling
data_lr_na_nor = data_lr_na_nor[:, np.newaxis, :, :]
data_lr_na_nor_resize = data_lr_na_nor_resize[:, np.newaxis, :, :]
data_hr_na_nor = data_hr_na_nor[:, np.newaxis, :, :]

data_lr_i_nor = data_lr_i_nor[:, np.newaxis, :, :]
data_lr_i_nor_resize = data_lr_i_nor_resize[:, np.newaxis, :, :]
data_hr_i_nor = data_hr_i_nor[:, np.newaxis, :, :]

data_lr_o_nor = data_lr_o_nor[:, np.newaxis, :, :]
data_lr_o_nor_resize = data_lr_o_nor_resize[:, np.newaxis, :, :]
data_hr_o_nor = data_hr_o_nor[:, np.newaxis, :, :]

# LR dataset
# Originally there was the gold dataset which accepted the number 1,
# Then the other 3 datasets (2, 3, 4) and then this dataset.
# Hence the suffix here is 5.
data_lr_nor_5 = np.concatenate((data_lr_na_nor,
                                data_lr_i_nor,
                                data_lr_o_nor),
                               axis=axis_images_or_channels)

data_lr_nor_resize_5 = np.concatenate((data_lr_na_nor_resize,
                                       data_lr_i_nor_resize,
                                       data_lr_o_nor_resize),
                                      axis=axis_images_or_channels)

data_hr_nor_5 = np.concatenate((data_hr_na_nor,
                                data_hr_i_nor,
                                data_hr_o_nor),
                               axis=axis_images_or_channels)

#%%

# Figures that were not included in the analyses due to failed or
# low-quality measurement as describes in the manuscript
images_to_remove = [2, 3, 13, 14, 24, 25, 29, 32]

#%%

# Loading file names
files_naio4_all = pickle.load(open('file_naio4.pkl', 'rb'))
files_naio4_all = np.delete(files_naio4_all, images_to_remove, axis=0)

# Setting parameters of the model
align_corners_mode = False
if inter_mode == 'nearest':
    align_corners_mode = None
else:
    align_corners_mode = False

lr_rate = 0.001
alpha = 0.5

# The datasets, LR not resized, LR resized as input to the model,
# and HR as ground truth (GT)
X_test_ref = data_lr_nor_5
X_test = data_lr_nor_resize_5
y_test = data_hr_nor_5

X_test_ref = np.delete(X_test_ref, images_to_remove, axis=0)
X_test = np.delete(X_test, images_to_remove, axis=0)
y_test = np.delete(y_test, images_to_remove, axis=0)

X_test = torch.Tensor(X_test)
y_test = torch.Tensor(y_test)

dataset_test = TensorDataset(X_test, y_test)
test_loader = torch.utils.data.DataLoader(dataset=dataset_test,
                                          batch_size=X_test.shape[0],
                                          shuffle=False)

# Setting the pre-trained model that was trained on all the 3 datasets,
# Sand Beads, K2_O2_Cr7, and NaCl
model = EncoderDecoderWithSkipConnectionsHeavy()
model.to(device)

checkpoint = torch.load('../saved_model/model_weights.pth')
model.load_state_dict(checkpoint)

# Estimation loop
with torch.no_grad():
    model.eval()
    loss_t_ = 0
    for images_t, gt_t in test_loader:
        print(images_t.shape)
        images_t = images_t.to(device)
        gt_t = gt_t.to(device)
        reconstructed_t = model(images_t)

to_vis_test = images_t.detach().to('cpu').numpy()
to_vis_gt_test = gt_t.detach().to('cpu').numpy()
to_vis_test_pred = reconstructed_t.detach().to('cpu').numpy()

# Iterating over the images for metrics calculation and visualization
for img_idx in range(to_vis_test.shape[0]):
    file_read = files_naio4_all[img_idx]
    file_name = file_read

    # Plotting
    fig = plt.figure(dpi=300, figsize=[10, 4])
    plt.subplot(1, 2, 1)
    plt.imshow(X_test_ref[img_idx, channel_to_vis], cmap=cmap)
    plt.title("Input - " + file_name)
    plt.subplot(1, 2, 2)
    plt.imshow(to_vis_test_pred[img_idx, channel_to_vis], cmap=cmap)
    plt.title('Estimated')
    plt.show()

# Intensity Analysis
# Raw data
data_hr_raw = np.concatenate((data_hr_na,
                              data_hr_i,
                              data_hr_o),
                             axis=axis_images_or_channels)

data_hr_raw = np.delete(data_hr_raw, images_to_remove, axis=0)

# Concatenating the min and max values for inverse transform
# of reconstruction normalized images
mins_hr = np.concatenate((mins_hr_na,
                          mins_hr_i,
                          mins_hr_o),
                         axis=axis_images_or_channels)

maxes_hr = np.concatenate((maxes_hr_na,
                           maxes_hr_i,
                           maxes_hr_o),
                          axis=axis_images_or_channels)

mins_hr = np.delete(mins_hr, images_to_remove, axis=0)
maxes_hr = np.delete(maxes_hr, images_to_remove, axis=0)

# Copy the images
model_estim_images = to_vis_test_pred.copy()
model_estim_images = model_estim_images[:, 0, :, :]

#%%

# Performing intensity analysis
intensity_analysis(data_hr_raw, model_estim_images,
                   mins_hr, maxes_hr,
                   files_naio4_all)
