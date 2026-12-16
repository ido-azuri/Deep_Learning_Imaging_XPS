#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 28 19:02:49 2025

@author: ido
"""

# Importing packages
import os
import pickle

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import cv2
from skimage.metrics import (peak_signal_noise_ratio,
                             structural_similarity,
                             mean_squared_error,
                             normalized_root_mse)

from skimage.restoration import estimate_sigma
from skimage.measure import (blur_effect,
                             manders_overlap_coeff)

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch import nn, optim

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import KFold, GroupKFold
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

# Set to True to apply augmentation on training set. Otherwise, set False.
# In that work, augmentation were examined but for the productive calculations,
# they were not used, since the results were similar with and without agumentations.
with_augmentation = False

# If False, groups images from the same physical field together in cross validation 
fov_mixed = False
# The groups. First index is for the dataset and second one represents physical field
groups = ['1_1', '1_2', '1_3', '1_4', '1_5', '1_6', '1_7', '1_8',
          '1_1', '1_2', '1_3', '1_4', '1_5', '1_6', '1_7', '1_8',
          '1_1', '1_2', '1_3', '1_4', '1_5', '1_6', '1_7', '1_8',
          '2_1', '2_2', '2_3', '2_4', '2_5', '2_6', '2_7',
          '2_1', '2_2', '2_3', '2_4', '2_5', '2_6', '2_7',
          '2_1', '2_2', '2_3', '2_4', '2_5', '2_6', '2_7',
          '3_1', '3_2', '3_3', '3_4', '3_5', '3_6', '3_7', '3_8', '3_9', '3_10', '3_11',
          '3_1', '3_2', '3_3', '3_4', '3_5', '3_6', '3_7', '3_8', '3_9', '3_10', '3_11']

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

# Finetuning the learning rate and mixing losses parameter (alpha),
# with 5-fold cross validation on training set.
# In our case, a few values for alpha was experienced
# and in the productive computations we set it to 0.5
lr_rate_ = [0.00025, 0.0005, 0.00075, 0.001, 0.00125, 0.0015]
alpha_ = [0.5]

# Iterate over the different learning rates
for lr_rate in lr_rate_:
    for alpha in alpha_:

        # Creating a folder to store the results
        folder_name = 'rnd_' + str(rand_state) + '_model_' + model_suffix + '_lr_' + str(lr_rate) + '_alpha_' + str(alpha)

        # Setting the metrics for calculation for all CV folds
        correlation_coeff_ref_cv = []
        correlation_coeff_test_cv = []

        normalized_root_mse_ref_cv = []
        normalized_root_mse_test_cv = []

        mse_ref_cv = []
        mse_test_cv = []

        structural_similarity_ref_cv = []
        structural_similarity_test_cv = []

        peak_signal_noise_ratio_ref_cv = []
        peak_signal_noise_ratio_test_cv = []

        manders_overlap_coeff_ref_cv = []
        manders_overlap_coeff_test_cv = []

        blur_effect_ref_cv = []
        blur_effect_test_cv = []
        blur_effect_gt_cv = []

        estimate_sigma_ref_cv = []
        estimate_sigma_test_cv = []
        estimate_sigma_gt_cv = []

        # 5-fold cross validation on training
        if fov_mixed == True:
            kf = KFold(n_splits=5, shuffle=True, random_state=rand_state)
            kf_split = kf.split(data_lr_nor_resize)
        elif fov_mixed == False:
            kf = GroupKFold(n_splits=5)
            kf_split = kf.split(data_lr_nor_resize, groups=groups)
            
        for train_index, test_index in kf_split:
            print(train_index, test_index)
            X_train_ref = data_lr_nor[train_index]
            X_test_ref = data_lr_nor[test_index]

            X_train, X_test = data_lr_nor_resize[train_index], data_lr_nor_resize[test_index]
            y_train, y_test = data_hr_nor[train_index], data_hr_nor[test_index]

            strings_elements_array_train = strings_elements_array_cv[train_index]
            strings_elements_array_test = strings_elements_array_cv[test_index]

            X_train = torch.Tensor(X_train)
            y_train = torch.Tensor(y_train)

            X_test = torch.Tensor(X_test)
            y_test = torch.Tensor(y_test)
            
            if with_augmentation == True:
                x1 = TF.rotate(X_train, 90)
                y1 = TF.rotate(y_train, 90)
                
                x2 = TF.rotate(X_train, 180)
                y2 = TF.rotate(y_train, 180)
                
                x3 = TF.rotate(X_train, 270)
                y3 = TF.rotate(y_train, 270)
                
                X_train = torch.cat((X_train, x1, x2, x3))
                y_train = torch.cat((y_train, y1, y2, y3))
                
            dataset_train = TensorDataset(X_train, y_train)
            train_loader = DataLoader(dataset=dataset_train,
                                      batch_size=batch_size,
                                      shuffle=True)

            dataset_test = TensorDataset(X_test, y_test)
            test_loader = DataLoader(dataset=dataset_test,
                                     batch_size=X_test.shape[0],
                                     shuffle=False)

            # Set the model
            if light_model == True:
                model = EncoderDecoderWithSkipConnectionsLight()
            else:
                model = EncoderDecoderWithSkipConnectionsHeavy()
            model.to(device)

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
                plt.legend(['Train Loss', 'Test Loss - (CV)'])
                plt.show()

            # Metrics for the given fold
            correlation_coeff_ref = []
            correlation_coeff_test = []

            normalized_root_mse_ref = []
            normalized_root_mse_test = []

            mse_ref = []
            mse_test = []

            structural_similarity_ref = []
            structural_similarity_test = []

            peak_signal_noise_ratio_ref = []
            peak_signal_noise_ratio_test = []

            manders_overlap_coeff_ref = []
            manders_overlap_coeff_test = []

            blur_effect_ref = []
            blur_effect_test = []
            blur_effect_gt = []

            estimate_sigma_ref = []
            estimate_sigma_test = []
            estimate_sigma_gt = []

            for img_idx in range(to_vis_gt_test.shape[0]):

                # Correlation Coefficient
                corr_coef_ref = np.corrcoef(X_test_ref[img_idx, channel_to_vis].ravel(),
                                            to_vis_gt_test[img_idx, channel_to_vis][::4,::4].ravel())[0, 1]
                correlation_coeff_ref.append(corr_coef_ref)

                corr_coef_test = np.corrcoef(to_vis_gt_test[img_idx, channel_to_vis][::4,::4].ravel(),
                                             to_vis_test_pred[img_idx, channel_to_vis][::4,::4].ravel())[0, 1]
                correlation_coeff_test.append(corr_coef_test)

                # NRMSE
                nrmse_ref = normalized_root_mse(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                X_test_ref[img_idx, channel_to_vis])
                normalized_root_mse_ref.append(nrmse_ref)

                nrmse_test = normalized_root_mse(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                 to_vis_test_pred[img_idx, channel_to_vis][::4,::4])
                normalized_root_mse_test.append(nrmse_test)

                # MSE
                mse_ref_ = mean_squared_error(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                              X_test_ref[img_idx, channel_to_vis])
                mse_ref.append(mse_ref_)

                mse_test_ = mean_squared_error(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                               to_vis_test_pred[img_idx, channel_to_vis][::4,::4])
                mse_test.append(mse_test_)

                # MSSIM
                mssim_ref = structural_similarity(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                  X_test_ref[img_idx, channel_to_vis],
                                                  data_range=1.0)
                structural_similarity_ref.append(mssim_ref)

                mssim_test = structural_similarity(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                   to_vis_test_pred[img_idx, channel_to_vis][::4,::4],
                                                   data_range=1.0)
                structural_similarity_test.append(mssim_test)

                # PSNR
                psnr_ref = peak_signal_noise_ratio(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                   X_test_ref[img_idx, channel_to_vis],
                                                   data_range=1.0)
                peak_signal_noise_ratio_ref.append(psnr_ref)

                psnr_test = peak_signal_noise_ratio(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                    to_vis_test_pred[img_idx, channel_to_vis][::4,::4],
                                                    data_range=1.0)
                peak_signal_noise_ratio_test.append(psnr_test)

                # Manders Overlap Coeff
                molc_ref = manders_overlap_coeff(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                 X_test_ref[img_idx, channel_to_vis])
                manders_overlap_coeff_ref.append(molc_ref)

                molc_test = manders_overlap_coeff(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                  to_vis_test_pred[img_idx, channel_to_vis][::4,::4])
                manders_overlap_coeff_test.append(molc_test)

                # Blur Effect
                blur_ref = blur_effect(X_test_ref[img_idx, channel_to_vis])
                blur_effect_ref.append(blur_ref)

                blur_test = blur_effect(to_vis_test_pred[img_idx, channel_to_vis])
                blur_effect_test.append(blur_test)

                blur_gt = blur_effect(to_vis_gt_test[img_idx, channel_to_vis])
                blur_effect_gt.append(blur_gt)

                # Estimate Sigma
                es_sig_ref = estimate_sigma(np.uint8(X_test_ref[img_idx, channel_to_vis] * 255))
                estimate_sigma_ref.append(es_sig_ref)

                es_sig_test = estimate_sigma(np.uint8(to_vis_test_pred[img_idx, channel_to_vis] * 255))
                estimate_sigma_test.append(es_sig_test)

                es_sig_gt = estimate_sigma(np.uint8(to_vis_gt_test[img_idx, channel_to_vis] * 255))
                estimate_sigma_gt.append(es_sig_gt)

            # Appending the metric for the given fold to the list of the folds
            correlation_coeff_ref_cv.append(correlation_coeff_ref)
            correlation_coeff_test_cv.append(correlation_coeff_test)

            normalized_root_mse_ref_cv.append(normalized_root_mse_ref)
            normalized_root_mse_test_cv.append(normalized_root_mse_test)

            mse_ref_cv.append(mse_ref)
            mse_test_cv.append(mse_test)

            structural_similarity_ref_cv.append(structural_similarity_ref)
            structural_similarity_test_cv.append(structural_similarity_test)

            peak_signal_noise_ratio_ref_cv.append(peak_signal_noise_ratio_ref)
            peak_signal_noise_ratio_test_cv.append(peak_signal_noise_ratio_test)

            manders_overlap_coeff_ref_cv.append(manders_overlap_coeff_ref)
            manders_overlap_coeff_test_cv.append(manders_overlap_coeff_test)

            blur_effect_ref_cv.append(blur_effect_ref)
            blur_effect_test_cv.append(blur_effect_test)
            blur_effect_gt_cv.append(blur_effect_gt)

            estimate_sigma_ref_cv.append(estimate_sigma_ref)
            estimate_sigma_test_cv.append(estimate_sigma_test)
            estimate_sigma_gt_cv.append(estimate_sigma_gt)

            # Plotting for train and test fold
            # Notice that for train, the Input to visulize is the upscaled LR image
            # And for test it is the image before upscaling
            # It is good to visulize both options,
            # although for different images, just for visual examination
            rand_train = np.random.randint(0, to_vis_train.shape[0])
            if to_plot:
                print('TRAIN')
                plt.figure(dpi=120, figsize=[10, 4])
                plt.subplot(1, 3, 1)
                plt.imshow(to_vis_train[rand_train, channel_to_vis], cmap=cmap)
                plt.title("Input")
                plt.subplot(1, 3, 2)
                plt.imshow(to_vis_gt[rand_train, channel_to_vis], cmap=cmap)
                plt.title('Ground Truth')
                plt.subplot(1, 3, 3)
                plt.imshow(to_vis_train_pred[rand_train, channel_to_vis], cmap=cmap)
                plt.title('Estimated')
                plt.show()

            rand_test = np.random.randint(0, to_vis_test.shape[0])
            if to_plot:
                print('TEST')
                plt.figure(dpi=120, figsize=[10, 4])
                plt.subplot(1, 3, 1)
                plt.imshow(X_test_ref[rand_test, channel_to_vis], cmap=cmap)
                plt.title("Input")
                plt.subplot(1, 3, 2)
                plt.imshow(to_vis_gt_test[rand_test, channel_to_vis], cmap=cmap)
                plt.title('Ground Truth')
                plt.subplot(1, 3, 3)
                plt.imshow(to_vis_test_pred[rand_test, channel_to_vis], cmap=cmap)
                plt.title('Estimated')
                plt.show()

        # Averaging the metrics for all 5 folds
        cc_mean_ref = pd.DataFrame(correlation_coeff_ref_cv).mean(1).mean()
        cc_std_ref = pd.DataFrame(correlation_coeff_ref_cv).std(1).mean()
        cc_mean_test = pd.DataFrame(correlation_coeff_test_cv).mean(1).mean()
        cc_std_test = pd.DataFrame(correlation_coeff_test_cv).std(1).mean()
        print('CC MEAN REF: ', cc_mean_ref, '+- ', cc_std_ref)
        print('CC MEAN TEST: ', cc_mean_test, '+- ', cc_std_test)

        print()
        nrmse_mean_ref = pd.DataFrame(normalized_root_mse_ref_cv).mean(1).mean()
        nrmse_std_ref = pd.DataFrame(normalized_root_mse_ref_cv).std(1).mean()
        nrmse_mean_test = pd.DataFrame(normalized_root_mse_test_cv).mean(1).mean()
        nrmse_std_test = pd.DataFrame(normalized_root_mse_test_cv).std(1).mean()
        print('NRMSE MEAN REF: ', nrmse_mean_ref, '+- ', nrmse_std_ref)
        print('NRMSE MEAN TEST: ', nrmse_mean_test, '+- ', nrmse_std_test)

        print()
        mse_mean_ref = pd.DataFrame(mse_ref_cv).mean(1).mean()
        mse_std_ref = pd.DataFrame(mse_ref_cv).std(1).mean()
        mse_mean_test = pd.DataFrame(mse_test_cv).mean(1).mean()
        mse_std_test = pd.DataFrame(mse_test_cv).std(1).mean()
        print('NRMSE MEAN REF: ', mse_mean_ref, '+- ', mse_std_ref)
        print('NRMSE MEAN TEST: ', mse_mean_test, '+- ', mse_std_test)

        print()
        mssim_mean_ref = pd.DataFrame(structural_similarity_ref_cv).mean(1).mean()
        mssim_std_ref = pd.DataFrame(structural_similarity_ref_cv).std(1).mean()
        mssim_mean_test = pd.DataFrame(structural_similarity_test_cv).mean(1).mean()
        mssim_std_test = pd.DataFrame(structural_similarity_test_cv).std(1).mean()
        print('MSSIM MEAN REF: ', mssim_mean_ref, '+- ', mssim_std_ref)
        print('MSSIM MEAN TEST: ', mssim_mean_test, '+- ', mssim_std_test)

        print()
        psnr_mean_ref = pd.DataFrame(peak_signal_noise_ratio_ref_cv).mean(1).mean()
        psnr_std_ref = pd.DataFrame(peak_signal_noise_ratio_ref_cv).std(1).mean()
        psnr_mean_test = pd.DataFrame(peak_signal_noise_ratio_test_cv).mean(1).mean()
        psnr_std_test = pd.DataFrame(peak_signal_noise_ratio_test_cv).std(1).mean()
        print('PSNR MEAN REF: ', psnr_mean_ref, '+- ', psnr_std_ref)
        print('PSNR MEAN TEST: ', psnr_mean_test, '+- ', psnr_std_test)

        print()
        molc_mean_ref = pd.DataFrame(manders_overlap_coeff_ref_cv).mean(1).mean()
        molc_std_ref = pd.DataFrame(manders_overlap_coeff_ref_cv).std(1).mean()
        molc_mean_test = pd.DataFrame(manders_overlap_coeff_test_cv).mean(1).mean()
        molc_std_test = pd.DataFrame(manders_overlap_coeff_test_cv).std(1).mean()
        print('MOLC MEAN REF: ', molc_mean_ref, '+- ', molc_std_ref)
        print('MOLC MEAN TEST: ', molc_mean_test, '+- ', molc_std_test)

        print()
        be_mean_ref = pd.DataFrame(blur_effect_ref_cv).mean(1).mean()
        be_std_ref = pd.DataFrame(blur_effect_ref_cv).std(1).mean()
        be_mean_gt = pd.DataFrame(blur_effect_gt_cv).mean(1).mean()
        be_std_gt = pd.DataFrame(blur_effect_gt_cv).std(1).mean()
        be_mean_test = pd.DataFrame(blur_effect_test_cv).mean(1).mean()
        be_std_test = pd.DataFrame(blur_effect_test_cv).std(1).mean()

        print('BE MEAN REF: ', be_mean_ref, '+- ', be_std_ref)
        print('BE MEAN GT: ', be_mean_gt, '+- ', be_std_gt)
        print('BE MEAN TEST: ', be_mean_test, '+- ', be_std_test)

        print()
        sig_mean_ref = pd.DataFrame(estimate_sigma_ref_cv).mean(1).mean()
        sig_std_ref = pd.DataFrame(estimate_sigma_ref_cv).std(1).mean()
        sig_mean_gt = pd.DataFrame(estimate_sigma_gt_cv).mean(1).mean()
        sig_std_gt = pd.DataFrame(estimate_sigma_gt_cv).std(1).mean()
        sig_mean_test = pd.DataFrame(estimate_sigma_test_cv).mean(1).mean()
        sig_std_test = pd.DataFrame(estimate_sigma_test_cv).std(1).mean()

        print('SIG MEAN REF: ', sig_mean_ref, '+- ', sig_std_ref)
        print('SIG MEAN GT: ', sig_mean_gt, '+- ', sig_std_gt)
        print('SIG MEAN TEST: ', sig_mean_test, '+- ', sig_std_test)

        metrics_names = ['Pearson_CC', 'NRMSE', 'MSSIM', 'PSNR', 'MOLC', 'BE', 'SIG', 'MSE']
        metrics_names_nr_gt = ['BE', 'SIG']

        # Preparing for dataframe
        metrics_mean_ref_cv = [cc_mean_ref, nrmse_mean_ref, mssim_mean_ref,
                               psnr_mean_ref, molc_mean_ref, be_mean_ref,
                               sig_mean_ref, mse_mean_ref]

        metrics_mean_test_cv = [cc_mean_test, nrmse_mean_test, mssim_mean_test,
                                psnr_mean_test, molc_mean_test, be_mean_test,
                                sig_mean_test, mse_mean_test]

        metrics_mean_gt_cv = [be_mean_gt, sig_mean_gt]

        # Having it in dataframe
        df_metrics_mean_ref_cv = pd.DataFrame([metrics_mean_ref_cv],
                                              columns=metrics_names)

        df_metrics_mean_test_cv = pd.DataFrame([metrics_mean_test_cv],
                                               columns=metrics_names)

        df_metrics_mean_gt_cv = pd.DataFrame([metrics_mean_gt_cv],
                                             columns=metrics_names_nr_gt)

        metrics_std_ref_cv = [cc_std_ref, nrmse_std_ref, mssim_std_ref,
                              psnr_std_ref, molc_std_ref, be_std_ref,
                              sig_std_ref, mse_std_ref]

        metrics_std_test_cv = [cc_std_test, nrmse_std_test, mssim_std_test,
                               psnr_std_test, molc_std_test, be_std_test,
                               sig_std_test, mse_std_test]

        metrics_std_gt_cv = [be_std_gt, sig_std_gt]

        df_metrics_std_ref_cv = pd.DataFrame([metrics_std_ref_cv],
                                             columns=metrics_names)

        df_metrics_std_test_cv = pd.DataFrame([metrics_std_test_cv],
                                              columns=metrics_names)

        df_metrics_std_gt_cv = pd.DataFrame([metrics_std_gt_cv],
                                            columns=metrics_names_nr_gt)

        # Saving
        os.mkdir(folder_name)

        df_metrics_mean_ref_cv.to_csv(folder_name + '/' + 'metrics_mean_ref_cv.csv')
        df_metrics_mean_test_cv.to_csv(folder_name + '/' + 'metrics_mean_test_cv.csv')
        df_metrics_mean_gt_cv.to_csv(folder_name + '/' + 'metrics_mean_gt_cv.csv')

        df_metrics_std_ref_cv.to_csv(folder_name + '/' + 'metrics_std_ref_cv.csv')
        df_metrics_std_test_cv.to_csv(folder_name + '/' + 'metrics_std_test_cv.csv')
        df_metrics_std_gt_cv.to_csv(folder_name + '/' + 'metrics_std_gt_cv.csv')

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

        if with_augmentation == True:
            x1 = TF.rotate(X_train, 90)
            y1 = TF.rotate(y_train, 90)
            
            x2 = TF.rotate(X_train, 180)
            y2 = TF.rotate(y_train, 180)
            
            x3 = TF.rotate(X_train, 270)
            y3 = TF.rotate(y_train, 270)
            
            X_train = torch.cat((X_train, x1, x2, x3))
            y_train = torch.cat((y_train, y1, y2, y3))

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
        #plt.show()
        plt.savefig(folder_name + '/' + 'train_test_loss.png')
        plt.close(fig)

        fig = plt.figure(dpi=150)
        plt.plot(losses_1, color='blue', linestyle='--')
        plt.plot(losses_test_1, color='green', linestyle='--')
        plt.legend(['Train Loss 1', 'Test Loss 1'])
        #plt.show()
        plt.savefig(folder_name + '/' + 'train_test_loss_1.png')
        plt.close(fig)

        fig = plt.figure(dpi=150)
        plt.plot(losses_2, color='blue', linestyle='--')
        plt.plot(losses_test_2, color='green', linestyle='--')
        plt.legend(['Train Loss 2', 'Test Loss 2'])
        #plt.show()
        plt.savefig(folder_name + '/' + 'train_test_loss_2.png')
        plt.close(fig)

        # Metrics for the testing set
        correlation_coeff_ref = []
        correlation_coeff_test = []
        # With average pooling on HR image for comparison with LR instead of just downsampling the HR image
        correlation_coeff_ref_avgpool = [] 
        # Full comparison of GT HR and resconstructed HR image instead of downsampling
        correlation_coeff_test_full_res = []

        normalized_root_mse_ref = []
        normalized_root_mse_test = []

        mse_ref = []
        mse_test = []

        structural_similarity_ref = []
        structural_similarity_test = []
        # With average pooling on HR image for comparison with LR instead of just downsampling the HR image
        structural_similarity_ref_avgpool = []
        # Full comparison of GT HR and resconstructed HR image instead of downsampling
        structural_similarity_test_full_res = []

        peak_signal_noise_ratio_ref = []
        peak_signal_noise_ratio_test = []

        manders_overlap_coeff_ref = []
        manders_overlap_coeff_test = []
        # With average pooling on HR image for comparison with LR instead of just downsampling the HR image
        manders_overlap_coeff_ref_avgpool = []
        # Full comparison of GT HR and resconstructed HR image instead of downsampling
        manders_overlap_coeff_test_full_res = []

        blur_effect_ref = []
        blur_effect_test = []
        blur_effect_gt = []

        estimate_sigma_ref = []
        estimate_sigma_test = []
        estimate_sigma_gt = []

        # Downsampling the HR images for examining the size effect in comparison to the LR
        # Note that conceptually this metric is not affected by the image size, however,
        # when the images are small, the metric is more sensitive.
        estimate_sigma_test_ds_avgpool = []
        estimate_sigma_gt_ds_avgpool = []

        # Average pooing for downsizing
        pool = nn.AvgPool2d(4, stride=4)

        for img_idx in range(to_vis_gt_test.shape[0]):
            # Correlation Coefficient
            corr_coef_ref = np.corrcoef(X_test_ref[img_idx, channel_to_vis].ravel(),
                                        to_vis_gt_test[img_idx, channel_to_vis][::4,::4].ravel())[0, 1]
            correlation_coeff_ref.append(corr_coef_ref)

            corr_coef_test = np.corrcoef(to_vis_gt_test[img_idx, channel_to_vis][::4,::4].ravel(),
                                         to_vis_test_pred[img_idx, channel_to_vis][::4,::4].ravel())[0, 1]
            correlation_coeff_test.append(corr_coef_test)

            pooled = pool(torch.tensor(to_vis_gt_test[None, None, img_idx, channel_to_vis]))[0, 0]
            corr_coef_ref_avg_pool = np.corrcoef(X_test_ref[img_idx, channel_to_vis].ravel(),
                                                 pooled.ravel())[0, 1]
            correlation_coeff_ref_avgpool.append(corr_coef_ref_avg_pool)
            
            corr_coef_test_full_res = np.corrcoef(to_vis_gt_test[img_idx, channel_to_vis].ravel(),
                                                  to_vis_test_pred[img_idx, channel_to_vis].ravel())[0, 1]
            correlation_coeff_test_full_res.append(corr_coef_test_full_res)

            # NRMSE
            nrmse_ref = normalized_root_mse(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                            X_test_ref[img_idx, channel_to_vis])
            normalized_root_mse_ref.append(nrmse_ref)

            nrmse_test = normalized_root_mse(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                             to_vis_test_pred[img_idx, channel_to_vis][::4,::4])
            normalized_root_mse_test.append(nrmse_test)

            # MSE
            mse_ref_ = mean_squared_error(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                          X_test_ref[img_idx, channel_to_vis])
            mse_ref.append(mse_ref_)

            mse_test_ = mean_squared_error(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                           to_vis_test_pred[img_idx, channel_to_vis][::4,::4])
            mse_test.append(mse_test_)

            # MSSIM
            mssim_ref = structural_similarity(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                              X_test_ref[img_idx, channel_to_vis],
                                              data_range=1.0)
            structural_similarity_ref.append(mssim_ref)

            mssim_test = structural_similarity(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                               to_vis_test_pred[img_idx, channel_to_vis][::4,::4],
                                               data_range=1.0)
            structural_similarity_test.append(mssim_test)

            mssim_ref_avg_pool = structural_similarity(np.array(pooled),
                                                       X_test_ref[img_idx, channel_to_vis],
                                                       data_range=1.0)
            structural_similarity_ref_avgpool.append(mssim_ref_avg_pool)
            
            mssim_test_full_res = structural_similarity(to_vis_gt_test[img_idx, channel_to_vis],
                                                        to_vis_test_pred[img_idx, channel_to_vis],
                                                        data_range=1.0)
            structural_similarity_test_full_res.append(mssim_test_full_res)

            # PSNR
            psnr_ref = peak_signal_noise_ratio(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                               X_test_ref[img_idx, channel_to_vis],
                                               data_range=1.0)
            peak_signal_noise_ratio_ref.append(psnr_ref)

            psnr_test = peak_signal_noise_ratio(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                                to_vis_test_pred[img_idx, channel_to_vis][::4,::4],
                                                data_range=1.0)
            peak_signal_noise_ratio_test.append(psnr_test)

            # Manders Overlap Coeff
            molc_ref = manders_overlap_coeff(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                             X_test_ref[img_idx, channel_to_vis])
            manders_overlap_coeff_ref.append(molc_ref)

            molc_test = manders_overlap_coeff(to_vis_gt_test[img_idx, channel_to_vis][::4,::4],
                                              to_vis_test_pred[img_idx, channel_to_vis][::4,::4])
            manders_overlap_coeff_test.append(molc_test)

            molc_ref_avg_pool = manders_overlap_coeff(np.array(pooled),
                                                      X_test_ref[img_idx, channel_to_vis])
            manders_overlap_coeff_ref_avgpool.append(molc_ref_avg_pool)
            
            molc_test_full_res = manders_overlap_coeff(to_vis_gt_test[img_idx, channel_to_vis],
                                                       to_vis_test_pred[img_idx, channel_to_vis])
            manders_overlap_coeff_test_full_res.append(molc_test_full_res)

            # Blur Effect
            blur_ref = blur_effect(X_test_ref[img_idx, channel_to_vis])
            blur_effect_ref.append(blur_ref)

            blur_test = blur_effect(to_vis_test_pred[img_idx, channel_to_vis])
            blur_effect_test.append(blur_test)

            blur_gt = blur_effect(to_vis_gt_test[img_idx, channel_to_vis])
            blur_effect_gt.append(blur_gt)

            # Estimate Sigma
            es_sig_ref = estimate_sigma(np.uint8(X_test_ref[img_idx, channel_to_vis] * 255))
            estimate_sigma_ref.append(es_sig_ref)

            es_sig_test = estimate_sigma(np.uint8(to_vis_test_pred[img_idx, channel_to_vis] * 255))
            estimate_sigma_test.append(es_sig_test)
            for_pool = np.uint8(to_vis_test_pred[img_idx, channel_to_vis] * 255)
            pooled = pool(torch.tensor(np.float32(for_pool[None, None, :, :])))
            es_sig_test_avgpool = estimate_sigma(np.uint8(pooled[0, 0]))
            estimate_sigma_test_ds_avgpool.append(es_sig_test_avgpool)

            es_sig_gt = estimate_sigma(np.uint8(to_vis_gt_test[img_idx, channel_to_vis] * 255))
            estimate_sigma_gt.append(es_sig_gt)
            for_pool = np.uint8(to_vis_gt_test[img_idx, channel_to_vis] * 255)
            pooled = pool(torch.tensor(np.float32(for_pool[None, None, :, :])))
            es_sig_gt_avgpool = estimate_sigma(np.uint8(pooled)[0, 0])
            estimate_sigma_gt_ds_avgpool.append(es_sig_gt_avgpool)
            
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
            #plt.show()
            plt.savefig(folder_name + '/' + 'test_image_eval_' + str(rand_test) + 'png')
            plt.close(fig)

        # Averaging and Std for the different metrics for the images in testing set
        cc_mean_ref = pd.DataFrame(correlation_coeff_ref).mean(0)[0]
        cc_std_ref = pd.DataFrame(correlation_coeff_ref).std(0)[0]
        cc_mean_test = pd.DataFrame(correlation_coeff_test).mean(0)[0]
        cc_std_test = pd.DataFrame(correlation_coeff_test).std(0)[0]
        print('CC MEAN REF: ', cc_mean_ref, '+- ', cc_std_ref)
        print('CC MEAN TEST: ', cc_mean_test, '+- ', cc_std_test)
        cc_mean_ref_avgpool = pd.DataFrame(correlation_coeff_ref_avgpool).mean(0)[0]
        cc_std_ref_avgpool = pd.DataFrame(correlation_coeff_ref_avgpool).std(0)[0]
        cc_mean_test_full_res = pd.DataFrame(correlation_coeff_test_full_res).mean(0)[0]
        cc_std_test_full_res = pd.DataFrame(correlation_coeff_test_full_res).std(0)[0]
        print('CC MEAN REF AVG POOL: ', cc_mean_ref_avgpool, '+- ', cc_std_ref_avgpool)
        print('CC MEAN TEST FULL RES: ', cc_mean_test_full_res, '+- ', cc_std_test_full_res)

        print()
        nrmse_mean_ref = pd.DataFrame(normalized_root_mse_ref).mean(0)[0]
        nrmse_std_ref = pd.DataFrame(normalized_root_mse_ref).std(0)[0]
        nrmse_mean_test = pd.DataFrame(normalized_root_mse_test).mean(0)[0]
        nrmse_std_test = pd.DataFrame(normalized_root_mse_test).std(0)[0]
        print('NRMSE MEAN REF: ', nrmse_mean_ref, '+- ', nrmse_std_ref)
        print('NRMSE MEAN TEST: ', nrmse_mean_test, '+- ', nrmse_std_test)

        print()
        mse_mean_ref = pd.DataFrame(mse_ref).mean(0)[0]
        mse_std_ref = pd.DataFrame(mse_ref).std(0)[0]
        mse_mean_test = pd.DataFrame(mse_test).mean(0)[0]
        mse_std_test = pd.DataFrame(mse_test).std(0)[0]
        print('MSE MEAN REF: ', mse_mean_ref, '+- ', mse_std_ref)
        print('MSE MEAN TEST: ', mse_mean_test, '+- ', mse_std_test)

        print()
        mssim_mean_ref = pd.DataFrame(structural_similarity_ref).mean(0)[0]
        mssim_std_ref = pd.DataFrame(structural_similarity_ref).std(0)[0]
        mssim_mean_test = pd.DataFrame(structural_similarity_test).mean(0)[0]
        mssim_std_test = pd.DataFrame(structural_similarity_test).std(0)[0]
        print('MSSIM MEAN REF: ', mssim_mean_ref, '+- ', mssim_std_ref)
        print('MSSIM MEAN TEST: ', mssim_mean_test, '+- ', mssim_std_test)
        mssim_mean_ref_avgpool = pd.DataFrame(structural_similarity_ref_avgpool).mean(0)[0]
        mssim_std_ref_avgpool = pd.DataFrame(structural_similarity_ref_avgpool).std(0)[0]
        mssim_mean_test_full_res = pd.DataFrame(structural_similarity_test_full_res).mean(0)[0]
        mssim_std_test_full_res = pd.DataFrame(structural_similarity_test_full_res).std(0)[0]
        print('MSSIM MEAN REF AVG POOL: ', mssim_mean_ref_avgpool, '+- ', mssim_std_ref_avgpool)
        print('MSSIM MEAN TEST FULL RES: ', mssim_mean_test_full_res, '+- ', mssim_std_test_full_res)

        print()
        psnr_mean_ref = pd.DataFrame(peak_signal_noise_ratio_ref).mean(0)[0]
        psnr_std_ref = pd.DataFrame(peak_signal_noise_ratio_ref).std(0)[0]
        psnr_mean_test = pd.DataFrame(peak_signal_noise_ratio_test).mean(0)[0]
        psnr_std_test = pd.DataFrame(peak_signal_noise_ratio_test).std(0)[0]
        print('PSNR MEAN REF: ', psnr_mean_ref, '+- ', psnr_std_ref)
        print('PSNR MEAN TEST: ', psnr_mean_test, '+- ', psnr_std_test)

        print()
        molc_mean_ref = pd.DataFrame(manders_overlap_coeff_ref).mean(0)[0]
        molc_std_ref = pd.DataFrame(manders_overlap_coeff_ref).std(0)[0]
        molc_mean_test = pd.DataFrame(manders_overlap_coeff_test).mean(0)[0]
        molc_std_test = pd.DataFrame(manders_overlap_coeff_test).std(0)[0]
        print('MOLC MEAN REF: ', molc_mean_ref, '+- ', molc_std_ref)
        print('MOLC MEAN TEST: ', molc_mean_test, '+- ', molc_std_test)
        molc_mean_ref_avgpool = pd.DataFrame(manders_overlap_coeff_ref_avgpool).mean(0)[0]
        molc_std_ref_avgpool = pd.DataFrame(manders_overlap_coeff_ref_avgpool).std(0)[0]
        molc_mean_test_full_res = pd.DataFrame(manders_overlap_coeff_test_full_res).mean(0)[0]
        molc_std_test_full_res = pd.DataFrame(manders_overlap_coeff_test_full_res).std(0)[0]
        print('MOLC MEAN REF AVG POOL: ', molc_mean_ref_avgpool, '+- ', molc_std_ref_avgpool)
        print('MOLC MEAN TEST FULL RES: ', molc_mean_test_full_res, '+- ', molc_std_test_full_res)

        print()
        be_mean_ref = pd.DataFrame(blur_effect_ref).mean(0)[0]
        be_std_ref = pd.DataFrame(blur_effect_ref).std(0)[0]
        be_mean_gt = pd.DataFrame(blur_effect_gt).mean(0)[0]
        be_std_gt = pd.DataFrame(blur_effect_gt).std(0)[0]
        be_mean_test = pd.DataFrame(blur_effect_test).mean(0)[0]
        be_std_test = pd.DataFrame(blur_effect_test).std(0)[0]

        print('BE MEAN REF: ', be_mean_ref, '+- ', be_std_ref)
        print('BE MEAN GT: ', be_mean_gt, '+- ', be_std_gt)
        print('BE MEAN TEST: ', be_mean_test, '+- ', be_std_test)

        print()
        sig_mean_ref = pd.DataFrame(estimate_sigma_ref).mean(0)[0]
        sig_std_ref = pd.DataFrame(estimate_sigma_ref).std(0)[0]
        sig_mean_gt = pd.DataFrame(estimate_sigma_gt).mean(0)[0]
        sig_std_gt = pd.DataFrame(estimate_sigma_gt).std(0)[0]
        sig_mean_test = pd.DataFrame(estimate_sigma_test).mean(0)[0]
        sig_std_test = pd.DataFrame(estimate_sigma_test).std(0)[0]
        print('SIG MEAN REF: ', sig_mean_ref, '+- ', sig_std_ref)
        print('SIG MEAN GT: ', sig_mean_gt, '+- ', sig_std_gt)
        print('SIG MEAN TEST: ', sig_mean_test, '+- ', sig_std_test)
        sig_mean_gt_avgpool = pd.DataFrame(estimate_sigma_gt_ds_avgpool).mean(0)[0]
        sig_std_gt_avgpool = pd.DataFrame(estimate_sigma_gt_ds_avgpool).std(0)[0]
        sig_mean_test_avgpool = pd.DataFrame(estimate_sigma_test_ds_avgpool).mean(0)[0]
        sig_std_test_avgpool = pd.DataFrame(estimate_sigma_test_ds_avgpool).std(0)[0]
        print('SIG MEAN GT AVG POOL: ', sig_mean_gt_avgpool, '+- ', sig_std_gt_avgpool)
        print('SIG MEAN TEST AVG POOL: ', sig_mean_test_avgpool, '+- ', sig_std_test_avgpool)

        metrics_names = ['Pearson_CC', 'NRMSE', 'MSSIM', 'PSNR', 'MOLC', 'BE', 'SIG', 'MSE']
        metrics_names_nr_gt = ['BE', 'SIG']

        metrics_mean_ref_t = [cc_mean_ref, nrmse_mean_ref, mssim_mean_ref,
                              psnr_mean_ref, molc_mean_ref, be_mean_ref,
                              sig_mean_ref, mse_mean_ref]

        metrics_mean_test_t = [cc_mean_test, nrmse_mean_test, mssim_mean_test,
                               psnr_mean_test, molc_mean_test, be_mean_test,
                               sig_mean_test, mse_mean_test]

        metrics_mean_gt_t = [be_mean_gt, sig_mean_gt]

        df_metrics_mean_ref_t = pd.DataFrame([metrics_mean_ref_t], columns=metrics_names)
        df_metrics_mean_test_t = pd.DataFrame([metrics_mean_test_t], columns=metrics_names)
        df_metrics_mean_gt_t = pd.DataFrame([metrics_mean_gt_t], columns=metrics_names_nr_gt)

        metrics_std_ref_t = [cc_std_ref, nrmse_std_ref, mssim_std_ref,
                             psnr_std_ref, molc_std_ref, be_std_ref,
                             sig_std_ref, mse_std_ref]

        metrics_std_test_t = [cc_std_test, nrmse_std_test, mssim_std_test,
                              psnr_std_test, molc_std_test, be_std_test,
                              sig_std_test, mse_std_test]

        metrics_std_gt_t = [be_std_gt, sig_std_gt]

        df_metrics_std_ref_t = pd.DataFrame([metrics_std_ref_t], columns=metrics_names)
        df_metrics_std_test_t = pd.DataFrame([metrics_std_test_t], columns=metrics_names)
        df_metrics_std_gt_t = pd.DataFrame([metrics_std_gt_t], columns=metrics_names_nr_gt)

        metrics_img_vals_ref_test_gt = [correlation_coeff_ref, correlation_coeff_test,
                                        normalized_root_mse_ref, normalized_root_mse_test,
                                        mse_ref, mse_test,
                                        structural_similarity_ref, structural_similarity_test,
                                        peak_signal_noise_ratio_ref, peak_signal_noise_ratio_test,
                                        manders_overlap_coeff_ref, manders_overlap_coeff_test,
                                        blur_effect_ref, blur_effect_gt, blur_effect_test,
                                        estimate_sigma_ref, estimate_sigma_gt, estimate_sigma_test]

        # Preparing metric values with avg pool and full res
        metrics_img_vals_ref_test_gt_avgpool_full_res = [correlation_coeff_ref_avgpool, correlation_coeff_test_full_res,
                                                         structural_similarity_ref_avgpool, structural_similarity_test_full_res,
                                                         manders_overlap_coeff_ref_avgpool, manders_overlap_coeff_test_full_res,
                                                         estimate_sigma_ref, estimate_sigma_gt, estimate_sigma_test,
                                                         estimate_sigma_gt_ds_avgpool, estimate_sigma_test_ds_avgpool]

        df_metrics_mean_ref_t.to_csv(folder_name + '/' + 'metrics_mean_ref_t.csv')
        df_metrics_mean_test_t.to_csv(folder_name + '/' + 'metrics_mean_test_t.csv')
        df_metrics_mean_gt_t.to_csv(folder_name + '/' + 'metrics_mean_gt_t.csv')

        df_metrics_std_ref_t.to_csv(folder_name + '/' + 'metrics_std_ref_t.csv')
        df_metrics_std_test_t.to_csv(folder_name + '/' + 'metrics_std_test_t.csv')
        df_metrics_std_gt_t.to_csv(folder_name + '/' + 'metrics_std_gt_t.csv')

        pickle.dump(metrics_img_vals_ref_test_gt,
                    open(folder_name + '/' + 'metrics_data_t.pkl', 'wb'))
        
        pickle.dump(metrics_img_vals_ref_test_gt_avgpool_full_res,
                    open(folder_name + '/' + 'metrics_data_avgpool_full_res_t.pkl', 'wb'))
        
        # Preparing metrics table and print it
        metrics_ref = [df_metrics_mean_ref_t.MSSIM[0],
                       df_metrics_mean_ref_t.Pearson_CC[0],
                       df_metrics_mean_ref_t.MOLC[0],
                       df_metrics_mean_ref_t.SIG[0]]

        metrics_test = [df_metrics_mean_test_t.MSSIM[0],
                        df_metrics_mean_test_t.Pearson_CC[0],
                        df_metrics_mean_test_t.MOLC[0],
                        df_metrics_mean_test_t.SIG[0]]
        df_ref_test = pd.DataFrame([metrics_ref, metrics_test],
                                   columns=['SSIM', 'Pearson CC', 'MOC', 'Estimated Sigma'],
                                   index=['REF', 'TEST'])

        print(df_ref_test)

        metrics_ref_avgpool= [mssim_mean_ref_avgpool,
                              cc_mean_ref_avgpool,
                              molc_mean_ref_avgpool,
                              df_metrics_mean_ref_t.SIG[0]]

        metrics_test_full_res = [mssim_mean_test_full_res,
                                 cc_mean_test_full_res,
                                 molc_test_full_res,
                                 df_metrics_mean_test_t.SIG[0]]

        df_ref_test_avgpool_full_res = pd.DataFrame([metrics_ref_avgpool,
                                                     metrics_test_full_res],
                                                    columns=['SSIM', 'Pearson CC', 'MOC', 'Estimated Sigma'],
                                                    index=['REF (AVG POOL)', 'TEST (FULL RES)'])

        print(df_ref_test_avgpool_full_res)

        df_ref_test.to_csv(folder_name + '/' + 'df_ref_test_us.csv')
        df_ref_test_avgpool_full_res.to_csv(folder_name + '/' + 'df_ref_test_avgpool_full_res_us.csv')

#%%
# IMPORTANTLY: All cross validation results for the different learning rates,
# and model architectures were analysed, and the optimal setting was chosen,
# for reporting the results in the study.
# For the evaluation of validation experiment (NaIO4) the model was trained
# on all the data, and was saved to a disc in the folder saved_model in that folder

# Additionally, for the selected setting, experimetal cross validation was
# also performed, when training each time on 2 experiments, and evaluating on
# the third experiment that was hold out.
# Ideally, this should be examined for different architectures and settings,
# but since large difference is not expected and for the sake of simplicity,
# it was done as reported here.
