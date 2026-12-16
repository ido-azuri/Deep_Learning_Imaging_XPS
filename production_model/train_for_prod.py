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

from models import (EncoderDecoderWithSkipConnectionsLight,
                    EncoderDecoderWithSkipConnectionsHeavy)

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

# Normalizing
data_lr_c_nor = normalize_data(data_lr_c)
data_hr_c_nor = normalize_data(data_hr_c)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor = normalize_data(data_hr_o)

data_lr_si_nor = normalize_data(data_lr_si)
data_hr_si_nor = normalize_data(data_hr_si)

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

data_lr_k_nor = normalize_data(data_lr_k)
data_hr_k_nor = normalize_data(data_hr_k)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor = normalize_data(data_hr_o)

data_lr_cr_nor = normalize_data(data_lr_cr)
data_hr_cr_nor = normalize_data(data_hr_cr)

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

data_lr_na_nor = normalize_data(data_lr_na)
data_hr_na_nor = normalize_data(data_hr_na)

data_lr_cl_nor = normalize_data(data_lr_cl)
data_hr_cl_nor = normalize_data(data_hr_cl)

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

# Preparing for training

X_train = data_lr_nor_resize
y_train = data_hr_nor

strings_elements_array_train = strings_elements_array.copy()

X_train = torch.Tensor(X_train)
y_train = torch.Tensor(y_train)

dataset_train = TensorDataset(X_train, y_train)
train_loader = DataLoader(dataset=dataset_train, batch_size=4, shuffle=True)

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

if to_plot:
    plt.figure(dpi=150)
    plt.plot(losses, color='blue', linestyle='--')
    plt.legend(['Train Loss'])
    plt.show()

#%%

# Saving the train model for production
model_path = "model_weights.pth"
torch.save(model.state_dict(), model_path)
