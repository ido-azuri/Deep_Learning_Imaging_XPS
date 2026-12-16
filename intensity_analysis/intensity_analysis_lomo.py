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

from torch.utils.data import TensorDataset, DataLoader

from torchmetrics.image import StructuralSimilarityIndexMeasure

from utils import normalize_data, resize_data, plot_pair
from utils import normalize_data_return_min_max, intensity_analysis

from models import (EncoderDecoderWithSkipConnectionsLight,
                    EncoderDecoderWithSkipConnectionsHeavy)

#%%

# Coosing the leave-one-material-out
# Set 1 for Beads dataset
# Set 2 for K2_O2_Cr7 dataset
# Set 3 for NaCl dataset
generalization_exp = 3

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

# Setting a random statge for the k-fold split
rand_state = 192

# Chose light or heavy model. For heavy model use False
light_model = False

if light_model == True:
    model_suffix = 'light'
else:
    model_suffix = 'heavy'

# Number of epochs and batch size
epochs = 80
batch_size = 4

# Mode for upsampling
inter_mode = 'bicubic'

# Color map for figures
cmap = 'turbo'

#%%

# Initiating GPU if it exists
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#%%

# Storing elements symbols
strings_elements = []

#%%

# Loading Sand Beads dataset
saving_path_sand = '../datasets/Sand/'

img_c_1_load = pickle.load(open(saving_path_sand + 'C_64_short.pkl', 'rb'))
img_c_2_load = pickle.load(open(saving_path_sand + 'C_256_long.pkl', 'rb'))

c_srtring = ['C'] * img_c_1_load.shape[0]
strings_elements += c_srtring

img_o_1_load = pickle.load(open(saving_path_sand + 'O_64_short.pkl', 'rb'))
img_o_2_load = pickle.load(open(saving_path_sand + 'O_256_long.pkl', 'rb'))

o_sb_srtring = ['O_1'] * img_o_1_load.shape[0]
strings_elements += o_sb_srtring

img_si_1_load = pickle.load(open(saving_path_sand + 'Si_64_short.pkl', 'rb'))
img_si_2_load = pickle.load(open(saving_path_sand + 'Si_256_long.pkl', 'rb'))

si_srtring = ['Si'] * img_si_1_load.shape[0]
strings_elements += si_srtring

#%%

# Loading K2_O2_Cr7 dataset
saving_path_k2o2cr7 = '../datasets/K2_O2_Cr7/'

img_k_short_load = pickle.load(open(saving_path_k2o2cr7 + 'K_64_short.pkl', 'rb'))
img_k_long_load = pickle.load(open(saving_path_k2o2cr7 + 'K_256_long.pkl', 'rb'))

k_srtring = ['K'] * img_k_short_load.shape[0]
strings_elements += k_srtring

img_o_short_load = pickle.load(open(saving_path_k2o2cr7 + 'O_64_short.pkl', 'rb'))
img_o_long_load = pickle.load(open(saving_path_k2o2cr7 + 'O_256_long.pkl', 'rb'))

o_kocr_srtring = ['O_2'] * img_o_short_load.shape[0]
strings_elements += o_kocr_srtring

img_cr_short_load = pickle.load(open(saving_path_k2o2cr7 + 'Cr_64_short.pkl', 'rb'))
img_cr_long_load = pickle.load(open(saving_path_k2o2cr7 + 'Cr_256_long.pkl', 'rb'))

cr_srtring = ['Cr'] * img_cr_short_load.shape[0]
strings_elements += cr_srtring

#%%

# Loading NaCl dataset
saving_path_nacl = '../datasets/NaCl/'

img_na_short_load = pickle.load(open(saving_path_nacl + 'Na_64_short.pkl', 'rb'))
img_na_long_load = pickle.load(open(saving_path_nacl + 'Na_256_long.pkl', 'rb'))

na_srtring = ['Na'] * img_na_short_load.shape[0]
strings_elements += na_srtring

img_cl_short_load = pickle.load(open(saving_path_nacl + 'Cl_64_short.pkl', 'rb'))
img_cl_long_load = pickle.load(open(saving_path_nacl + 'Cl_256_long.pkl', 'rb'))

cl_srtring = ['Cl'] * img_cl_short_load.shape[0]
strings_elements += cl_srtring

#%%

# Preparing Sand Beads dataset
# LR and HR images for the different elements
data_lr_c = img_c_1_load.copy()
data_hr_c = img_c_2_load.copy()

data_lr_o = img_o_1_load.copy()
data_hr_o = img_o_2_load.copy()

data_lr_si = img_si_1_load.copy()
data_hr_si = img_si_2_load.copy()

# Concatenating raw HR data for intensity analysis
if generalization_exp == 1:
    data_hr_raw = np.concatenate((data_hr_c,
                                  data_hr_o,
                                  data_hr_si),
                                 axis=0)

# Normalizing
# For HR images, returning also the min max value for inverse transformation later
# of reconstruction normalized images.
# It will be used for intensity analysis of raw and reconstruction images.
data_lr_c_nor = normalize_data(data_lr_c)
data_hr_c_nor, mins_hr_c, maxes_hr_c = normalize_data_return_min_max(data_hr_c)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor, mins_hr_o1, maxes_hr_o1 = normalize_data_return_min_max(data_hr_o)

data_lr_si_nor = normalize_data(data_lr_si)
data_hr_si_nor, mins_hr_si, maxes_hr_si = normalize_data_return_min_max(data_hr_si)

# Resizing
if resize_to_upscale == True:
    data_lr_c_nor_resize = resize_data(data_lr_c_nor, (256, 256))
    data_lr_o_nor_resize = resize_data(data_lr_o_nor, (256, 256))
    data_lr_si_nor_resize = resize_data(data_lr_si_nor, (256, 256))
else:
    data_lr_c_nor_resize = data_lr_c_nor.copy()
    data_lr_o_nor_resize = data_lr_o_nor.copy()
    data_lr_si_nor_resize = data_lr_si_nor.copy()

if to_plot:
    plot_pair(imgs1=data_lr_c_nor_resize,
              imgs2=data_hr_c_nor,
              titles=['C - LR, NOR, Resize', 'C - HR, NOR'],
              with_color_bar=True)

    plot_pair(imgs1=data_lr_o_nor_resize,
              imgs2=data_hr_o_nor,
              titles=['O - LR, NOR, Resize', 'O - HR, NOR'],
              with_color_bar=True)

    plot_pair(imgs1=data_lr_si_nor_resize,
              imgs2=data_hr_si_nor,
              titles=['Si - LR, NOR, Resize', 'Si - HR, NOR'],
              with_color_bar=True)

# Preparing it with the correct channel axes needs for the deep learning modeling
data_lr_c_nor = data_lr_c_nor[:, np.newaxis, :, :]
data_lr_c_nor_resize = data_lr_c_nor_resize[:, np.newaxis, :, :]
data_hr_c_nor = data_hr_c_nor[:, np.newaxis, :, :]

data_lr_o_nor = data_lr_o_nor[:, np.newaxis, :, :]
data_lr_o_nor_resize = data_lr_o_nor_resize[:, np.newaxis, :, :]
data_hr_o_nor = data_hr_o_nor[:, np.newaxis, :, :]

data_lr_si_nor = data_lr_si_nor[:, np.newaxis, :, :]
data_lr_si_nor_resize = data_lr_si_nor_resize[:, np.newaxis, :, :]
data_hr_si_nor = data_hr_si_nor[:, np.newaxis, :, :]

# LR dataset
# Originally there was the gold dataset which accepted the number 1,
# hence the suffix here is 2, and so on in the next datasets...
data_lr_nor_2 = np.concatenate((data_lr_c_nor,
                                data_lr_o_nor,
                                data_lr_si_nor),
                               axis=axis_images_or_channels)

# LR resized to HR dataset
data_lr_nor_resize_2 = np.concatenate((data_lr_c_nor_resize,
                                       data_lr_o_nor_resize,
                                       data_lr_si_nor_resize),
                                      axis=axis_images_or_channels)

# HR dataset
data_hr_nor_2 = np.concatenate((data_hr_c_nor,
                                data_hr_o_nor,
                                data_hr_si_nor),
                               axis=axis_images_or_channels)

#%%

# Same as for the Sand Beads data set as in the previous cell but for K2_O2_Cr7
# K2_O2_Cr7
data_lr_k = img_k_short_load.copy()
data_hr_k = img_k_long_load.copy()

data_lr_o = img_o_short_load.copy()
data_hr_o = img_o_long_load.copy()

data_lr_cr = img_cr_short_load.copy()
data_hr_cr = img_cr_long_load.copy()

# Concatenating raw HR data for intensity analysis
if generalization_exp == 2:
    data_hr_raw = np.concatenate((data_hr_k,
                                  data_hr_o,
                                  data_hr_cr),
                                 axis=0)

data_lr_k_nor = normalize_data(data_lr_k)
data_hr_k_nor, mins_hr_k, maxes_hr_k = normalize_data_return_min_max(data_hr_k)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor, mins_hr_o2, maxes_hr_o2 = normalize_data_return_min_max(data_hr_o)

data_lr_cr_nor = normalize_data(data_lr_cr)
data_hr_cr_nor, mins_hr_cr, maxes_hr_cr = normalize_data_return_min_max(data_hr_cr)

if resize_to_upscale == True:
    data_lr_k_nor_resize = resize_data(data_lr_k_nor, (256, 256))
    data_lr_o_nor_resize = resize_data(data_lr_o_nor, (256, 256))
    data_lr_cr_nor_resize = resize_data(data_lr_cr_nor, (256, 256))
else:
    data_lr_k_nor_resize = data_lr_k_nor.copy()
    data_lr_o_nor_resize = data_lr_o_nor.copy()
    data_lr_cr_nor_resize = data_lr_cr_nor.copy()

if to_plot:
    plot_pair(imgs1=data_lr_k_nor_resize,
              imgs2=data_hr_k_nor,
              titles=['K - LR, NOR, Resize', 'K - HR, NOR'],
              with_color_bar=True)

    plot_pair(imgs1=data_lr_o_nor_resize,
              imgs2=data_hr_o_nor,
              titles=['O - LR, NOR, Resize', 'O - HR, NOR'],
              with_color_bar=True)

    plot_pair(imgs1=data_lr_cr_nor_resize,
              imgs2=data_hr_cr_nor,
              titles=['Cr - LR, NOR, Resize',
                      'Cr - HR, NOR'], with_color_bar=True)

data_lr_k_nor = data_lr_k_nor[:, np.newaxis, :, :]
data_lr_k_nor_resize = data_lr_k_nor_resize[:, np.newaxis, :, :]
data_hr_k_nor = data_hr_k_nor[:, np.newaxis, :, :]

data_lr_o_nor = data_lr_o_nor[:, np.newaxis, :, :]
data_lr_o_nor_resize = data_lr_o_nor_resize[:, np.newaxis, :, :]
data_hr_o_nor = data_hr_o_nor[:, np.newaxis, :, :]

data_lr_cr_nor = data_lr_cr_nor[:, np.newaxis, :, :]
data_lr_cr_nor_resize = data_lr_cr_nor_resize[:, np.newaxis, :, :]
data_hr_cr_nor = data_hr_cr_nor[:, np.newaxis, :, :]

data_lr_nor_3 = np.concatenate((data_lr_k_nor,
                                data_lr_o_nor,
                                data_lr_cr_nor),
                               axis=axis_images_or_channels)

data_lr_nor_resize_3 = np.concatenate((data_lr_k_nor_resize,
                                       data_lr_o_nor_resize,
                                       data_lr_cr_nor_resize),
                                      axis=axis_images_or_channels)

data_hr_nor_3 = np.concatenate((data_hr_k_nor,
                                data_hr_o_nor,
                                data_hr_cr_nor),
                               axis=axis_images_or_channels)

#%%

# Same as for the Sand Beads data set as in the two previous cells but for NaCl
# NaCl
data_lr_na = img_na_short_load.copy()
data_hr_na = img_na_long_load.copy()

data_lr_cl = img_cl_short_load.copy()
data_hr_cl = img_cl_long_load.copy()

# Concatenating raw HR data for intensity analysis
if generalization_exp == 3:
    data_hr_raw = np.concatenate((data_hr_na,
                                  data_hr_cl),
                                 axis=0)

data_lr_na_nor = normalize_data(data_lr_na)
data_hr_na_nor, mins_hr_na, maxes_hr_na = normalize_data_return_min_max(data_hr_na)

data_lr_cl_nor = normalize_data(data_lr_cl)
data_hr_cl_nor, mins_hr_cl, maxes_hr_cl = normalize_data_return_min_max(data_hr_cl)

if resize_to_upscale == True:
    data_lr_na_nor_resize = resize_data(data_lr_na_nor, (256, 256))
    data_lr_cl_nor_resize = resize_data(data_lr_cl_nor, (256, 256))
else:
    data_lr_na_nor_resize = data_lr_na_nor.copy()
    data_lr_cl_nor_resize = data_lr_cl_nor.copy()

if to_plot:
    plot_pair(imgs1=data_lr_na_nor_resize,
              imgs2=data_hr_na_nor,
              titles=['Na - LR, NOR, Resize', 'Na - HR, NOR'],
              with_color_bar=True)

    plot_pair(imgs1=data_lr_cl_nor_resize,
              imgs2=data_hr_cl_nor,
              titles=['Cl - LR, NOR, Resize', 'Cl - HR, NOR'],
              with_color_bar=True)

data_lr_na_nor = data_lr_na_nor[:, np.newaxis, :, :]
data_lr_na_nor_resize = data_lr_na_nor_resize[:, np.newaxis, :, :]
data_hr_na_nor = data_hr_na_nor[:, np.newaxis, :, :]

data_lr_cl_nor = data_lr_cl_nor[:, np.newaxis, :, :]
data_lr_cl_nor_resize = data_lr_cl_nor_resize[:, np.newaxis, :, :]
data_hr_cl_nor = data_hr_cl_nor[:, np.newaxis, :, :]

data_lr_nor_4 = np.concatenate((data_lr_na_nor,
                                data_lr_cl_nor),
                               axis=axis_images_or_channels)

data_lr_nor_resize_4 = np.concatenate((data_lr_na_nor_resize,
                                       data_lr_cl_nor_resize),
                                      axis=axis_images_or_channels)

data_hr_nor_4 = np.concatenate((data_hr_na_nor,
                                data_hr_cl_nor),
                               axis=axis_images_or_channels)

#%%

# Preparing a LR and HR datasets that composed of all the 3 datasets
data_lr_nor = np.concatenate((data_lr_nor_2,
                              data_lr_nor_3,
                              data_lr_nor_4),
                              axis=0)

data_lr_nor_resize = np.concatenate((data_lr_nor_resize_2,
                                     data_lr_nor_resize_3,
                                     data_lr_nor_resize_4),
                                     axis=0)

data_hr_nor = np.concatenate((data_hr_nor_2,
                              data_hr_nor_3,
                              data_hr_nor_4),
                              axis=0)

strings_elements_array = strings_elements.copy()
strings_elements_array = np.array(strings_elements_array)

#%%

# Start and end indices for datasets
idx_exp_1 = [0, 27]
idx_exp_2 = [27, 51]
idx_exp_3 = [51, 75]

#%%

# Preparing training and testing set (the leaved-material-out)
if generalization_exp == 1:
    X_train_ref = data_lr_nor[idx_exp_2[0]: idx_exp_3[1]]
    X_test_ref = data_lr_nor[idx_exp_1[0]: idx_exp_1[1]]

    X_train, X_test = data_lr_nor_resize[idx_exp_2[0]: idx_exp_3[1]], data_lr_nor_resize[idx_exp_1[0]: idx_exp_1[1]]
    y_train, y_test = data_hr_nor[idx_exp_2[0]: idx_exp_3[1]], data_hr_nor[idx_exp_1[0]: idx_exp_1[1]]

    strings_elements_array_train = strings_elements_array[idx_exp_2[0]: idx_exp_3[1]]
    strings_elements_array_test = strings_elements_array[idx_exp_1[0]: idx_exp_1[1]]

    # Concatenating the min and max values for inverse transform
    # of reconstruction normalized images
    mins_hr = np.concatenate((mins_hr_c,
                              mins_hr_o1,
                              mins_hr_si),
                             axis=axis_images_or_channels)

    maxes_hr = np.concatenate((maxes_hr_c,
                               maxes_hr_o1,
                               maxes_hr_si),
                              axis=axis_images_or_channels)
elif generalization_exp == 2:
    X_train_ref = np.concatenate((data_lr_nor[idx_exp_1[0]: idx_exp_1[1]],
                                  data_lr_nor[idx_exp_3[0]: idx_exp_3[1]]),
                                  axis=0)
    X_test_ref = data_lr_nor[idx_exp_2[0]: idx_exp_2[1]]

    X_train = np.concatenate((data_lr_nor_resize[idx_exp_1[0]: idx_exp_1[1]],
                                  data_lr_nor_resize[idx_exp_3[0]: idx_exp_3[1]]),
                                  axis=0)
    X_test = data_lr_nor_resize[idx_exp_2[0]: idx_exp_2[1]]

    y_train = np.concatenate((data_hr_nor[idx_exp_1[0]: idx_exp_1[1]],
                              data_hr_nor[idx_exp_3[0]: idx_exp_3[1]]),
                              axis=0)
    y_test = data_hr_nor[idx_exp_2[0]: idx_exp_2[1]]

    strings_elements_array_train = np.concatenate((strings_elements_array[idx_exp_1[0]: idx_exp_1[1]],
                                                    strings_elements_array[idx_exp_3[0]: idx_exp_3[1]]),
                                                    axis=0)
    strings_elements_array_test = strings_elements_array[idx_exp_2[0]: idx_exp_2[1]]

    # Concatenating the min and max values for inverse transform
    # of reconstruction normalized images
    mins_hr = np.concatenate((mins_hr_k,
                              mins_hr_o2,
                              mins_hr_cr),
                             axis=axis_images_or_channels)

    maxes_hr = np.concatenate((maxes_hr_k,
                               maxes_hr_o2,
                               maxes_hr_cr),
                              axis=axis_images_or_channels)
elif generalization_exp == 3:
    X_train_ref = data_lr_nor[idx_exp_1[0]: idx_exp_2[1]]
    X_test_ref = data_lr_nor[idx_exp_3[0]: idx_exp_3[1]]

    X_train, X_test = data_lr_nor_resize[idx_exp_1[0]: idx_exp_2[1]], data_lr_nor_resize[idx_exp_3[0]: idx_exp_3[1]]
    y_train, y_test = data_hr_nor[idx_exp_1[0]: idx_exp_2[1]], data_hr_nor[idx_exp_3[0]: idx_exp_3[1]]

    strings_elements_array_train = strings_elements_array[idx_exp_1[0]: idx_exp_2[1]]
    strings_elements_array_test = strings_elements_array[idx_exp_3[0]: idx_exp_3[1]]

    # Concatenating the min and max values for inverse transform
    # of reconstruction normalized images
    mins_hr = np.concatenate((mins_hr_na,
                              mins_hr_cl),
                             axis=axis_images_or_channels)

    maxes_hr = np.concatenate((maxes_hr_na,
                               maxes_hr_cl),
                              axis=axis_images_or_channels)

#%%

X_train = torch.Tensor(X_train)
y_train = torch.Tensor(y_train)

X_test = torch.Tensor(X_test)
y_test = torch.Tensor(y_test)

dataset_train = TensorDataset(X_train, y_train)
train_loader = DataLoader(dataset=dataset_train, batch_size=4, shuffle=True)

dataset_test = TensorDataset(X_test, y_test)
test_loader = DataLoader(dataset=dataset_test, batch_size=X_test.shape[0], shuffle=False)

# Set the model
if light_model == True:
    model = EncoderDecoderWithSkipConnectionsLight()
else:
    model = EncoderDecoderWithSkipConnectionsHeavy()
model.to(device)

# Learning rate and loss components weight
lr_rate = 0.001
alpha = 0.5

# Defining the loss
loss_function_1 = nn.MSELoss()
loss_function_2 = StructuralSimilarityIndexMeasure(data_range=1).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr_rate)

# Storing variables
outputs = []
losses = []
losses_test = []

# Epochs loop
for epoch in range(epochs):
    model.train()
    loss_ = 0
    for images, gt in train_loader:
        print(images.shape)
        images = images.to(device)
        gt = gt.to(device)

        reconstructed = model(images)
        loss = alpha * loss_function_1(reconstructed, gt) + (1 - alpha) * (1 - loss_function_2(reconstructed, gt))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_ += loss.item()

        outputs.append((epoch, images, reconstructed))
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    losses.append(loss_ / len(train_loader))

    to_vis_train = images.detach().to('cpu').numpy()
    to_vis_gt = gt.detach().to('cpu').numpy()
    to_vis_train_pred = reconstructed.detach().to('cpu').numpy()

    # Eval loop for the test fold
    with torch.no_grad():
        model.eval()
        loss_t_ = 0
        for images_t, gt_t in test_loader:
            print(images_t.shape)
            images_t = images_t.to(device)
            gt_t = gt_t.to(device)

            reconstructed_t = model(images_t)
            loss_t = alpha * loss_function_1(reconstructed_t, gt_t) + (1 - alpha) * (1 - loss_function_2(reconstructed_t, gt_t))
            loss_t_ += loss_t.item()

        losses_test.append(loss_t_ / len(test_loader))

    to_vis_test = images_t.detach().to('cpu').numpy()
    to_vis_gt_test = gt_t.detach().to('cpu').numpy()
    to_vis_test_pred = reconstructed_t.detach().to('cpu').numpy()

if to_plot:
    plt.figure(dpi=150)
    plt.plot(losses, color='blue', linestyle='--')
    plt.plot(losses_test, color='green', linestyle='--')
    plt.legend(['Train Loss', 'Test Loss'])
    plt.show()

    for rand_test in range(to_vis_test.shape[0]):
        print('TEST')
        plt.figure(dpi=120, figsize=[10, 4])
        plt.subplot(1, 3, 1)
        plt.imshow(X_test_ref[rand_test, channel_to_vis], cmap=cmap)
        plt.title("Input - " + str(strings_elements_array_test[rand_test]))
        plt.subplot(1, 3, 2)
        plt.imshow(to_vis_gt_test[rand_test, channel_to_vis], cmap=cmap)
        plt.title('Ground Truth - ' + str(strings_elements_array_test[rand_test]))
        plt.subplot(1, 3, 3)
        plt.imshow(to_vis_test_pred[rand_test, channel_to_vis], cmap=cmap)
        plt.title('Estimated -' + str(strings_elements_array_test[rand_test]))
        plt.show()

#%%

# Copy the images
model_estim_images = to_vis_test_pred.copy()
model_estim_images = model_estim_images[:, 0, :, :]

#%%

# Performing intensity analysis
intensity_analysis(data_hr_raw, model_estim_images,
                   mins_hr, maxes_hr,
                   strings_elements_array_test)
