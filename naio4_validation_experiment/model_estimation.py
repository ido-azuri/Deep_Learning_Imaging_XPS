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
from torch import nn, optim

from torch.utils.data import TensorDataset, DataLoader

from utils import normalize_data, resize_data, plot_pair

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
data_lr_na_nor = normalize_data(data_lr_na)
data_hr_na_nor = normalize_data(data_hr_na)

data_lr_i_nor = normalize_data(data_lr_i)
data_hr_i_nor = normalize_data(data_hr_i)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor = normalize_data(data_hr_o)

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
test_loader = DataLoader(dataset=dataset_test,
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

# Metrics calculation
correlation_coeff_ref = []
correlation_coeff_test = []
# With average pooling on HR image for comparison with LR instead of just downsampling the HR image
correlation_coeff_ref_avgpool = []
# Full comparison of GT HR and resconstructed HR image instead of downsampling
correlation_coeff_test_full_res = []


normalized_root_mse_ref = []
normalized_root_mse_test = []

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

# Iterating over the images for metrics calculation and visualization
for img_idx in range(to_vis_test.shape[0]):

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

    # Manders Overlap Coeef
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

#%%

# Printing and calculates mean and std of metrics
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

# Arranging metrics to dataframes
metrics_names = ['Pearson_CC', 'NRMSE', 'MSSIM', 'PSNR', 'MOLC', 'BE', 'SIG']
metrics_names_nr_gt = ['BE', 'SIG']

metrics_mean_ref_us = [cc_mean_ref, nrmse_mean_ref, mssim_mean_ref,
                       psnr_mean_ref, molc_mean_ref,
                       be_mean_ref, sig_mean_ref]

metrics_mean_test_us = [cc_mean_test, nrmse_mean_test, mssim_mean_test,
                        psnr_mean_test, molc_mean_test,
                        be_mean_test, sig_mean_test]

metrics_mean_gt_us = [be_mean_gt, sig_mean_gt]

df_metrics_mean_ref_us = pd.DataFrame([metrics_mean_ref_us], columns=metrics_names)
df_metrics_mean_test_us = pd.DataFrame([metrics_mean_test_us], columns=metrics_names)
df_metrics_mean_gt_us = pd.DataFrame([metrics_mean_gt_us], columns=metrics_names_nr_gt)

metrics_std_ref_us = [cc_std_ref, nrmse_std_ref, mssim_std_ref,
                      psnr_std_ref, molc_std_ref,
                      be_std_ref, sig_std_ref]

metrics_std_test_us = [cc_std_test, nrmse_std_test, mssim_std_test,
                       psnr_std_test, molc_std_test,
                       be_std_test, sig_std_test]

metrics_std_gt_us = [be_std_gt, sig_std_gt]

df_metrics_std_ref_us = pd.DataFrame([metrics_std_ref_us], columns=metrics_names)
df_metrics_std_test_us = pd.DataFrame([metrics_std_test_us], columns=metrics_names)
df_metrics_std_gt_us = pd.DataFrame([metrics_std_gt_us], columns=metrics_names_nr_gt)

#%%

# Setting metrics calculation per image
metrics_img_ref_test_gt_us = [correlation_coeff_ref, correlation_coeff_test,
                              normalized_root_mse_ref, normalized_root_mse_test,
                              structural_similarity_ref, structural_similarity_test,
                              peak_signal_noise_ratio_ref, peak_signal_noise_ratio_test,
                              manders_overlap_coeff_ref, manders_overlap_coeff_test,
                              blur_effect_ref, blur_effect_gt, blur_effect_test,
                              estimate_sigma_ref, estimate_sigma_gt, estimate_sigma_test]

# Preparing metric values with avg pool and full res
metrics_img_ref_test_gt_avgpool_full_res_us = [correlation_coeff_ref_avgpool, correlation_coeff_test_full_res,
                                               structural_similarity_ref_avgpool, structural_similarity_test_full_res,
                                               manders_overlap_coeff_ref_avgpool, manders_overlap_coeff_test_full_res,
                                               estimate_sigma_ref, estimate_sigma_gt, estimate_sigma_test,
                                               estimate_sigma_gt_ds_avgpool, estimate_sigma_test_ds_avgpool]

#%%

# Preparing metrics table and print it
metrics_ref = [df_metrics_mean_ref_us.MSSIM[0],
               df_metrics_mean_ref_us.Pearson_CC[0],
               df_metrics_mean_ref_us.MOLC[0],
               df_metrics_mean_ref_us.SIG[0]]

metrics_test = [df_metrics_mean_test_us.MSSIM[0],
                df_metrics_mean_test_us.Pearson_CC[0],
                df_metrics_mean_test_us.MOLC[0],
                df_metrics_mean_test_us.SIG[0]]

df_ref_test = pd.DataFrame([metrics_ref, metrics_test],
                           columns=['SSIM', 'Pearson CC', 'MOC', 'Estimated Sigma'],
                           index=['REF', 'TEST'])

print(df_ref_test)

metrics_ref_avgpool= [mssim_mean_ref_avgpool,
                      cc_mean_ref_avgpool,
                      molc_mean_ref_avgpool,
                      df_metrics_mean_ref_us.SIG[0]]

metrics_test_full_res = [mssim_mean_test_full_res,
                         cc_mean_test_full_res,
                         molc_test_full_res,
                         df_metrics_mean_test_us.SIG[0]]

df_ref_test_avgpool_full_res = pd.DataFrame([metrics_ref_avgpool,
                                             metrics_test_full_res],
                                            columns=['SSIM', 'Pearson CC', 'MOC', 'Estimated Sigma'],
                                            index=['REF (AVG POOL)', 'TEST (FULL RES)'])

print(df_ref_test_avgpool_full_res)

path_to_save = 'metrics_validation_experiment/'
pickle.dump(metrics_img_ref_test_gt_us,
            open(path_to_save + 'metrics_data_us.pkl', 'wb'))

pickle.dump(metrics_img_ref_test_gt_avgpool_full_res_us,
            open(path_to_save + 'metrics_data_avgpool_full_res_us.pkl', 'wb'))

df_ref_test.to_csv(path_to_save + 'df_ref_test_us.csv')
df_ref_test_avgpool_full_res.to_csv(path_to_save + 'df_ref_test_avgpool_full_res_us.csv')
