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
import torchvision.transforms.functional as TF
from torch import nn, optim

from torch.utils.data import TensorDataset, DataLoader

from torchmetrics.image import StructuralSimilarityIndexMeasure

from utils import normalize_data, resize_data, plot_pair
from utils import normalize_data_return_min_max, intensity_analysis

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

# Notice CV splitting is not relevant to that script

# Selecting physical fields for the testing set
# If set to False, the physical fields that are reproted in the manuscript are chosen.
# If True, then hard coded the field of views that you are interested in fov_1, fov_2, and fov_3.
# Notice that False or True, represent grouping of elements from the same field of views.
is_fov_grouped = False
fov_1 = 0 # Bettwen 0-8 for the Sand Beads dataset
fov_2 = 0 # Between 0-7 for the K2_O2_Cr7 dataset
fov_3 = 0 # Between 0-11 for the NaCl dataset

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

# Concatenating raw HR data for intensity analysis
data_hr_raw_2 = np.concatenate((data_hr_c,
                                data_hr_o,
                                data_hr_si),
                               axis=0)

mins_hr_2 = list(mins_hr_c) + list(mins_hr_o1) + list(mins_hr_si)
maxes_hr_2 = list(maxes_hr_c) + list(maxes_hr_o1) + list(maxes_hr_si)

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

# Concatenating raw HR data for intensity analysis
data_hr_raw_3 = np.concatenate((data_hr_k,
                                data_hr_o,
                                data_hr_cr),
                               axis=0)

mins_hr_3 = list(mins_hr_k) + list(mins_hr_o2) + list(mins_hr_cr)
maxes_hr_3 = list(maxes_hr_k) + list(maxes_hr_o2) + list(maxes_hr_cr)

#%%

# Same as for the Sand Beads data set as in the two previous cells but for NaCl
# NaCl
data_lr_na = img_na_short_load.copy()
data_hr_na = img_na_long_load.copy()

data_lr_cl = img_cl_short_load.copy()
data_hr_cl = img_cl_long_load.copy()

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

# Concatenating raw HR data for intensity analysis
data_hr_raw_4 = np.concatenate((data_hr_na,
                                data_hr_cl),
                               axis=0)

mins_hr_4 = list(mins_hr_na) + list(mins_hr_cl)
maxes_hr_4 = list(maxes_hr_na) + list(maxes_hr_cl)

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

data_hr = np.concatenate((data_hr_raw_2,
                          data_hr_raw_3,
                          data_hr_raw_4),
                         axis=0)

strings_elements_array = strings_elements.copy()
strings_elements_array = np.array(strings_elements_array)

mins_hr = np.array(mins_hr_2 + mins_hr_3 + mins_hr_4)
maxes_hr = np.array(maxes_hr_2 + maxes_hr_3 + maxes_hr_4)

#%%

# Here, many splits were examined for training-testing sets
# It included random generation and hard coded selected generation
# Below (for_validation_exp = [1, 10, 19, 30, 38, 46, 54, 66]),
# is the hard coded selection for reproducibility as appears in that study


# For field of views that are reported in the manuscript
if is_fov_grouped == False:
    for_validation_exp = [1, 10, 19, 30, 38, 46, 54, 66]

# Alternatively, if is_fov_grouped was set above to True,
# it selects them according to fov_1, fov_2, and fov_3.
# For field of views that are grouped together
if is_fov_grouped == True:
    for_validation_exp = [0 + fov_1, 9 + fov_1, 18 + fov_1,
                          27 + fov_2, 27 + 8 + fov_2, + 27 + 8 + 8 + fov_2,
                          51 + fov_3, 51 + 12 + fov_3]

strings_elements_array_extract = strings_elements_array[for_validation_exp]
print(strings_elements_array_extract)

# Creating the testing set, and remove it from the training set
data_lr_nor_validation_exp = data_lr_nor[for_validation_exp]
data_lr_nor = np.delete(data_lr_nor, for_validation_exp, 0)

data_lr_nor_resize_validation_exp = data_lr_nor_resize[for_validation_exp]
data_lr_nor_resize = np.delete(data_lr_nor_resize, for_validation_exp, 0)

data_hr_nor_validation_exp = data_hr_nor[for_validation_exp]
data_hr_nor = np.delete(data_hr_nor, for_validation_exp, 0)

data_hr_raw_validation_exp = data_hr[for_validation_exp]

mins_hr_validation_exp = mins_hr[for_validation_exp]
maxes_hr_validation_exp = maxes_hr[for_validation_exp]

strings_elements_array_cv = np.delete(strings_elements_array, for_validation_exp, 0)

#%%

# Set a parameter for the interpolation in the decoder.
# For the bicubic interpolation align_corners_mode is False, as standard choise,
# that matches that of OpenCV
align_corners_mode = False
if inter_mode == 'nearest':
    align_corners_mode = None
else:
    align_corners_mode = False

#%%

# Now, after the cross validation, training on all the training set
# and estimating on testing set.
# IMPORTANTLY: All cross validation results for the different
# learning rates and model architectures were analysed,
# and the optimal setting was chosen for
# reporting the results in the study.
# For the evaluation of validation experiment (NaIO4),
# the model was trained on all the data,
# and was saved to a disc in the folder saved_model in that folder

# Preparing the training and testing set
X_train_ref = data_lr_nor
X_test_ref = data_lr_nor_validation_exp

X_train, X_test = data_lr_nor_resize, data_lr_nor_resize_validation_exp
y_train, y_test = data_hr_nor, data_hr_nor_validation_exp

X_train = torch.Tensor(X_train)
y_train = torch.Tensor(y_train)

X_test = torch.Tensor(X_test)
y_test = torch.Tensor(y_test)

dataset_train = TensorDataset(X_train, y_train)
train_loader = DataLoader(dataset=dataset_train,
                          batch_size=batch_size,
                          shuffle=True)

dataset_test = TensorDataset(X_test, y_test)
test_loader = DataLoader(dataset=dataset_test,
                         batch_size=X_test.shape[0],
                         shuffle=False)

# Setting the model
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
losses_1 = []
losses_2 = []

losses_test = []
losses_test_1 = []
losses_test_2 = []

# Epochs loop
for epoch in range(epochs):
    model.train()
    loss_ = 0
    loss_1_ = 0
    loss_2_ = 0
    for images, gt in train_loader:
        print(images.shape)
        images = images.to(device)
        gt = gt.to(device)

        reconstructed = model(images)
        loss = alpha * loss_function_1(reconstructed, gt) + (1 - alpha) * (1 - loss_function_2(reconstructed, gt))
        loss_1 = loss_function_1(reconstructed, gt)
        loss_2 = 1 - loss_function_2(reconstructed, gt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_ += loss.item()
        loss_1_ += loss_1.item()
        loss_2_ += loss_2.item()
        outputs.append((epoch, images, reconstructed))
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    losses.append(loss_ / len(train_loader))
    losses_1.append(loss_1_ / len(train_loader))
    losses_2.append(loss_2_ / len(train_loader))

    to_vis_train = images.detach().to('cpu').numpy()
    to_vis_gt = gt.detach().to('cpu').numpy()
    to_vis_train_pred = reconstructed.detach().to('cpu').numpy()

    # Eval loop for the testing set
    with torch.no_grad():
        model.eval()
        loss_t_ = 0
        loss_t_1_ = 0
        loss_t_2_ = 0
        for images_t, gt_t in test_loader:
            print(images_t.shape)
            images_t = images_t.to(device)
            gt_t = gt_t.to(device)

            reconstructed_t = model(images_t)
            loss_t = alpha * loss_function_1(reconstructed_t, gt_t) + (1 - alpha) * (1 - loss_function_2(reconstructed_t, gt_t))
            loss_t_ += loss_t.item()

            loss_t_1_ += loss_function_1(reconstructed_t, gt_t).item()
            loss_t_2_ += (1 - loss_function_2(reconstructed_t, gt_t).item())

        losses_test.append(loss_t_ / len(test_loader))
        losses_test_1.append(loss_t_1_ / len(test_loader))
        losses_test_2.append(loss_t_2_ / len(test_loader))

    to_vis_test = images_t.detach().to('cpu').numpy()
    to_vis_gt_test = gt_t.detach().to('cpu').numpy()
    to_vis_test_pred = reconstructed_t.detach().to('cpu').numpy()

# Plotting
fig = plt.figure(dpi=150)
plt.plot(losses, color='blue', linestyle='--')
plt.plot(losses_test, color='green', linestyle='--')
plt.legend(['Train Loss', 'Test Loss'])
plt.show()

# Plotting for train and test sets
# Notice that for train, the Input to visulize is the upscaled LR image
# And for test it is the image before upscaling
# It is good to visulize both options,
# although for different images, just for visual examination
rand_train = np.random.randint(0, to_vis_train.shape[0])
if to_plot:
    print('TRAIN')
    plt.figure(dpi=120, figsize=[10, 4])
    plt.subplot(1, 3, 1)
    plt.imshow(to_vis_train[rand_train, channel_to_vis])
    plt.title("Input")
    plt.subplot(1, 3, 2)
    plt.imshow(to_vis_gt[rand_train, channel_to_vis])
    plt.title('Ground Truth')
    plt.subplot(1, 3, 3)
    plt.imshow(to_vis_train_pred[rand_train, channel_to_vis])
    plt.title('Estimated')
    plt.show()

for rand_test in range(to_vis_test.shape[0]):
    print('TEST')
    fig = plt.figure(dpi=200, figsize=[10, 4])
    plt.subplot(1, 3, 1)
    plt.imshow(X_test_ref[rand_test, channel_to_vis], cmap=cmap)
    plt.title("Input - " + str(strings_elements_array_extract[rand_test]) + '\n64x64 Pixels')
    plt.axis('off')
    plt.subplot(1, 3, 2)
    plt.imshow(to_vis_gt_test[rand_test, channel_to_vis], cmap=cmap)
    plt.title('Ground Truth - ' + str(strings_elements_array_extract[rand_test]) + '\n256x256 Pixels')
    plt.axis('off')
    plt.subplot(1, 3, 3)
    plt.imshow(to_vis_test_pred[rand_test, channel_to_vis], cmap=cmap)
    plt.title('Estimated - ' + str(strings_elements_array_extract[rand_test]) + '\n256x256 Pixels')
    plt.axis('off')
    plt.show()

#%%

# Copy the images
model_estim_images = to_vis_test_pred.copy()
model_estim_images = model_estim_images[:, 0, :, :]

#%%

# Performing intensity analysis
strings_elements_array_extract_2 = strings_elements_array_extract.copy()
strings_elements_array_extract_2[1] = 'O'
strings_elements_array_extract_2[4] = 'O'
intensity_analysis(data_hr_raw_validation_exp, model_estim_images,
                   mins_hr_validation_exp, maxes_hr_validation_exp,
                   strings_elements_array_extract_2)

#%%

# Getting min max medians from the training set
maxes_hr_for_median = np.delete(maxes_hr, for_validation_exp, 0)
mins_hr_for_median = np.delete(mins_hr, for_validation_exp, 0)

maxes_ds_1 = maxes_hr_for_median[0:24]
max_med_c = np.median(maxes_ds_1[0:8])
max_med_o1 = np.median(maxes_ds_1[8:8+8])
max_med_si = np.median(maxes_ds_1[8+8:8+8+8])

maxes_ds_2 = maxes_hr_for_median[24:24+21]
max_med_k = np.median(maxes_ds_2[0:7])
max_med_o2 = np.median(maxes_ds_2[7:7+7])
max_med_cr = np.median(maxes_ds_2[7+7:7+7+7])

maxes_ds_3 = maxes_hr_for_median[24+21:24+21+22]
max_med_na = np.median(maxes_ds_3[0:11])
max_med_cl = np.median(maxes_ds_3[11:11+11])

maxes_med = [max_med_c, max_med_o1, max_med_si,
             max_med_k, max_med_o2, max_med_cr,
             max_med_na, max_med_cl]

maxes_med = np.array(maxes_med)

mins_ds_1 = mins_hr_for_median[0:24]
min_med_c = np.median(mins_ds_1[0:8])
min_med_o1 = np.median(mins_ds_1[8:8+8])
min_med_si = np.median(mins_ds_1[8+8:8+8+8])

mins_ds_2 = mins_hr_for_median[24:24+21]
min_med_k = np.median(mins_ds_2[0:7])
min_med_o2 = np.median(mins_ds_2[7:7+7])
min_med_cr = np.median(mins_ds_2[7+7:7+7+7])

mins_ds_3 = mins_hr_for_median[24+21:24+21+22]
min_med_na = np.median(mins_ds_3[0:11])
min_med_cl = np.median(mins_ds_3[11:11+11])

mins_med = [min_med_c, min_med_o1, min_med_si,
            min_med_k, min_med_o2, min_med_cr,
            min_med_na, min_med_cl]

mins_med = np.array(mins_med)

#%%

# Performing intensity analysis with min max constants that derived from
# the training set data only
mins_med_and_gt = np.concatenate((mins_med[None], mins_hr_validation_exp[None]), axis=0)
maxes_med_and_gt = np.concatenate((maxes_med[None], maxes_hr_validation_exp[None]), axis=0)

#%%

intensity_analysis(data_hr_raw_validation_exp, model_estim_images,
                   mins_hr=mins_med_and_gt,
                   maxes_hr=maxes_med_and_gt,
                   lb=strings_elements_array_extract_2)

