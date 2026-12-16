#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 10 10:37:12 2026

@author: ido
"""

# Importing packages
import pickle

import numpy as np
import matplotlib.pyplot as plt
import cv2

import pingouin as pg
import pandas as pd

from utils import normalize_data
from utils import normalize_data_return_min_max
from utils import intensity_analysis

from skimage.metrics import (peak_signal_noise_ratio,
                             structural_similarity,
                             mean_squared_error,
                             normalized_root_mse)

from skimage.restoration import estimate_sigma
from skimage.measure import (blur_effect,
                             manders_overlap_coeff)

#%%

# Color map for figures
cmap='turbo'

#%%

# Functions: denoise_and_upscale, load_metrics_test, load_metrics_lomo_val_exp, and stats_and_plots

# The function for examining the traditional methods
def denoise_and_upscale(imgs_lr, imgs_hr, blur_m, blur_k, upscale, labels):
    '''

    Parameters
    ----------
    imgs_lr : float in a numpy array form (N, y, x)
        LR images - normalized.
    imgs_hr : TYPE
        HR images - normalized.
    blur_m : blurring method - string
        Can be 'median' for median blurring or 'gaussian' for Gaussian blurring.
    blur_k : integer
        Size of blurring kernel.
    upscale : upscaling mehtod - string
        Can be 'cubic' or 'lanczos4'.
    labels : list or numpy array of labels
        Labels of elements.

    Returns
    -------
    metrics_df, metrics_all, np.array(estimated_images)
        metrics_df - calculated average metrics HR images and denoised upscaled images.
        metrics_all - list of list of calculated metrics (per image).
        np.array(estimated_images) - numpy array of the denoised upscaled images.

    '''
    corr_coef = []
    ssim_metric = []
    moc = []
    sigma_h = []
    sigma_denoised_upscaled = []
    count_img = 0
    estimated_images = []
    for img_l, img_h in zip(imgs_lr, imgs_hr):
        if blur_m == 'median':
            denoise = cv2.blur(img_l, (blur_k, blur_k))
        elif blur_m == 'gaussian':
            denoise = cv2.GaussianBlur(img_l, (blur_k, blur_k), 0)
        else:
            print('ERROR in Denoising Method - CHECK!!!')
            denoise = img_l.copy()
        if upscale == 'cubic':
            denoised_upscaled = cv2.resize(denoise,
                                           None,
                                           fx=4, fy=4,
                                           interpolation=cv2.INTER_CUBIC)
        elif upscale == 'lanczos4':
            denoised_upscaled = cv2.resize(denoise,
                                           None,
                                           fx=4, fy=4,
                                           interpolation=cv2.INTER_LANCZOS4)
        else:
            print('ERROR in Upscaling Method - CHECK!!!')

        estimated_images.append(denoised_upscaled)

        label =labels[count_img]

        plt.figure(dpi=300, figsize=[8.5, 3])
        plt.subplot(1, 3, 1)
        plt.imshow(img_l, cmap=cmap)
        plt.title(label + ' - LR')
        plt.axis('off')
        plt.subplot(1, 3, 2)
        plt.imshow(img_h, cmap=cmap)
        plt.title(label + ' - HR GT')
        plt.axis('off')
        plt.subplot(1, 3, 3)
        plt.imshow(denoised_upscaled, cmap=cmap)
        plt.title(label + ' - HR Traditional Methods')
        plt.axis('off')
        plt.show()

        corr = np.corrcoef(img_h.ravel(), denoised_upscaled.ravel())[0, 1]
        corr_coef.append(corr)

        ssim = structural_similarity(img_h, denoised_upscaled, data_range=1.0)
        ssim_metric.append(ssim)

        mandres = manders_overlap_coeff(img_h, denoised_upscaled)
        moc.append(mandres)

        sig = estimate_sigma(np.uint8(img_h * 255))
        sigma_h.append(sig)
        sig_denoised_upscaled = estimate_sigma(np.uint8(denoised_upscaled * 255))
        sigma_denoised_upscaled.append(sig_denoised_upscaled)

        count_img += 1

    metrics_all = [corr_coef, ssim_metric, moc, sigma_denoised_upscaled]
    ssim_mean = np.mean(ssim_metric)
    pcc_mean = np.mean(corr_coef)
    moc_mean = np.mean(moc)
    sig_h_mean = np.mean(sigma_h)
    sig_denoised_upscaled_mean = np.mean(sigma_denoised_upscaled)

    metrics = np.array([ssim_mean, pcc_mean, moc_mean, sig_denoised_upscaled_mean])
    metrics = np.expand_dims(metrics, axis=0)
    metrics_df = pd.DataFrame(metrics, columns=['SSIM', 'PCC', 'MOC', 'NSD'])
    return metrics_df, metrics_all, np.array(estimated_images)

#%%

# Loading relelvant metrics for testing set
def load_metrics_test(path, path_avgpool_full_res):
    '''
    Parameters
    ----------
    path : string
        Path to the metrics.
    path_avgpool_full_res : string
        path to the avg and full res metrics.

    Returns
    -------
    metrics_1 : list of lists of the metrics
        The different metrics that were calculated.
    metrics_2 : list of lists of the metrics
        The different metrics that were calculated.
    '''
    [corr_ref, corr_test,
     _, _,
     _, _,
     ssim_ref, ssim_test,
     _, _,
     manders_ref, manders_test,
     _, _, _,
     sigma_ref, sigma_gt, sigma_test] = pickle.load(open(path, 'rb'))

    [corr_ref_avgpool, corr_test_full_res,
     ssim_ref_avgpool, ssim_test_full_res,
     manders_ref_avg_pool, manders_test_full_res,
     sigma_ref, sigma_gt, sigma_test,
     sigma_gt_avgpool, sigma_test_avgpool] = pickle.load(open(path_avgpool_full_res, 'rb'))

    metrics_1 = [corr_ref, corr_test,
                 ssim_ref, ssim_test,
                 manders_ref, manders_test,
                 sigma_ref, sigma_gt, sigma_test]

    metrics_2 = [corr_ref_avgpool, corr_test_full_res,
                 ssim_ref_avgpool, ssim_test_full_res,
                 manders_ref_avg_pool, manders_test_full_res,
                 sigma_gt_avgpool, sigma_test_avgpool]

    metrics_relevant = [corr_test_full_res,
                        ssim_test_full_res,
                        manders_test_full_res,
                        sigma_test]

    return metrics_1, metrics_2, metrics_relevant

# Loading relevant metrics for LOMO and Validation Experiment
# Notice, that originally, in testing set there is one more metric
# that is not in the LOMO and validation experiment calculations,
# so another function is set to that
def load_metrics_lomo_val_exp(path, path_avgpool_full_res):
    '''
    Parameters
    ----------
    path : string
        Path to the metrics.
    path_avgpool_full_res : string
        path to the avg and full res metrics.

    Returns
    -------
    metrics_1 : list of lists of the metrics
        The different metrics that were calculated.
    metrics_2 : list of lists of the metrics
        The different metrics that were calculated.
    '''
    [corr_ref, corr_test,
     _, _,
     ssim_ref, ssim_test,
     _, _,
     manders_ref, manders_test,
     _, _, _,
     sigma_ref, sigma_gt, sigma_test] = pickle.load(open(path, 'rb'))

    [corr_ref_avgpool, corr_test_full_res,
     ssim_ref_avgpool, ssim_test_full_res,
     manders_ref_avg_pool, manders_test_full_res,
     sigma_ref, sigma_gt, sigma_test,
     sigma_gt_avgpool, sigma_test_avgpool] = pickle.load(open(path_avgpool_full_res, 'rb'))

    metrics_1 = [corr_ref, corr_test,
                 ssim_ref, ssim_test,
                 manders_ref, manders_test,
                 sigma_ref, sigma_gt, sigma_test]

    metrics_2 = [corr_ref_avgpool, corr_test_full_res,
                 ssim_ref_avgpool, ssim_test_full_res,
                 manders_ref_avg_pool, manders_test_full_res,
                 sigma_gt_avgpool, sigma_test_avgpool]

    metrics_relevant = [corr_test_full_res,
                        ssim_test_full_res,
                        manders_test_full_res,
                        sigma_test]

    return metrics_1, metrics_2, metrics_relevant

# IMPORTANT: here the Wilcoxon paired test was applied.
# In some cases the p-values and RBC (effect size) for the different comparisons are the same.
# This is completely valid, and mathematically correct.
# It means that we are hitting the absolute mathematical floor of the test,
# and it is not a bug or a mistake.
# This values can be confidently reported.
# Additionally, the RBC effect size was used in this work because it is
# appropriate for small sample size.

def stats_and_plots(metrics_1, metrics_2):
    '''
    Parameters
    ----------
    metrics_1 : list of lists of the metrics
        Metrics: PCC, SSIM, MOC, NDS for TM
    metrics_2 : list of lists of the metrics
        PCC, SSIM, MOC, NDS for FULL RES

    Returns
    -------
    None. Statistical Analysis and plotting
    '''
    metrics_1_names = ['PCC',
                       'SSIM',
                       'MOC',
                       'NSD']

    print('STATISTICAL ANALYSIS')
    for metric_n in range(0, len(metrics_1_names)):
        metric = metrics_1_names[metric_n]
        p_val = pg.wilcoxon(metrics_1[metric_n], metrics_2[metric_n])['p_val']
        rbc = pg.wilcoxon(metrics_1[metric_n], metrics_2[metric_n])['RBC']

        plt.boxplot([metrics_1[metric_n], metrics_2[metric_n]])
        plt.xticks([1, 2], ['TM', 'MPE'])
        plt.title(metric)
        plt.show()
        print(metric)
        print('p-value: ', p_val.iloc[0])
        print('RBC: ', rbc.iloc[0])
        print()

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
data_hr_o_sand_beads = data_hr_o.copy()

data_lr_si = img_si_1_load.copy()
data_hr_si = img_si_2_load.copy()

#%%

# Normalizing
data_lr_c_nor = normalize_data(data_lr_c)
data_hr_c_nor, mins_hr_c, maxes_hr_c = normalize_data_return_min_max(data_hr_c)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor, mins_hr_o1, maxes_hr_o1 = normalize_data_return_min_max(data_hr_o)
data_lr_o_nor_sand_beads = data_lr_o_nor.copy()
data_hr_o_nor_sand_beads = data_hr_o_nor.copy()

data_lr_si_nor = normalize_data(data_lr_si)
data_hr_si_nor, mins_hr_si, maxes_hr_si = normalize_data_return_min_max(data_hr_si)

imgs_lr = np.concatenate((data_lr_c_nor,
                          data_lr_o_nor,
                          data_lr_si_nor),
                         axis=0)

imgs_hr = np.concatenate((data_hr_c_nor,
                          data_hr_o_nor,
                          data_hr_si_nor),
                         axis=0)

# Concatenating raw HR data for intensity analysis
data_hr_raw = np.concatenate((data_hr_c,
                              data_hr_o,
                              data_hr_si),
                             axis=0)

# Concatenating the min and max values for inverse transform
# of reconstruction normalized images
mins_hr = np.concatenate((mins_hr_c,
                          mins_hr_o1,
                          mins_hr_si),
                         axis=0)

maxes_hr = np.concatenate((maxes_hr_c,
                           maxes_hr_o1,
                           maxes_hr_si),
                          axis=0)

mins_hr_1 = mins_hr.copy()
maxes_hr_1 = maxes_hr.copy()

#%%

# Metrics calculation for denosing and upscaling
# For Sand Beads
metrics_df, metrics_all, estimated_images = denoise_and_upscale(imgs_lr,
                                                                imgs_hr,
                                                                blur_m='gaussian',
                                                                blur_k=15,
                                                                upscale='lanczos4',
                                                                labels=strings_elements[0:27])
print(metrics_df)

#%%

# Intensity analysis
intensity_analysis(data_hr_raw, estimated_images, mins_hr, maxes_hr, strings_elements[0:27])

#%%

# Setting paths
path_cv_exp_1 = '../leave_one_material_out/sio2/'
val_metrics = 'metrics_data_ve.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_ve.pkl'

# Loading metrics
# metrics_relevant are PCC, SSIM, MOC, and NSDS for full-res for MPC
_, _, metrics_relevant = load_metrics_lomo_val_exp(path_cv_exp_1 + val_metrics,
                                                 path_cv_exp_1 + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('CV Experiment SiO2 Statistical Analysis:')
stats_and_plots(metrics_all, metrics_relevant)

#%%

# K2_O2_Cr7
data_lr_k = img_k_short_load.copy()
data_hr_k = img_k_long_load.copy()

data_lr_o = img_o_short_load.copy()
data_hr_o = img_o_long_load.copy()
data_hr_o_k2o2cr7 = data_hr_o.copy()

data_lr_cr = img_cr_short_load.copy()
data_hr_cr = img_cr_long_load.copy()

#%%

# Normalizing
data_lr_k_nor = normalize_data(data_lr_k)
data_hr_k_nor, mins_hr_k, maxes_hr_k = normalize_data_return_min_max(data_hr_k)

data_lr_o_nor = normalize_data(data_lr_o)
data_hr_o_nor, mins_hr_o2, maxes_hr_o2 = normalize_data_return_min_max(data_hr_o)
data_lr_o_nor_k2o2cr7 = data_lr_o_nor.copy()
data_hr_o_nor_k2o2cr7 = data_hr_o_nor.copy()

data_lr_cr_nor = normalize_data(data_lr_cr)
data_hr_cr_nor, mins_hr_cr, maxes_hr_cr = normalize_data_return_min_max(data_hr_cr)

imgs_lr = np.concatenate((data_lr_k_nor,
                          data_lr_o_nor,
                          data_lr_cr_nor),
                         axis=0)

imgs_hr = np.concatenate((data_hr_k_nor,
                          data_hr_o_nor,
                          data_hr_cr_nor),
                         axis=0)

# Concatenating raw HR data for intensity analysis
data_hr_raw = np.concatenate((data_hr_k,
                              data_hr_o,
                              data_hr_cr),
                             axis=0)

# Concatenating the min and max values for inverse transform
# of reconstruction normalized images
mins_hr = np.concatenate((mins_hr_k,
                          mins_hr_o2,
                          mins_hr_cr),
                         axis=0)

maxes_hr = np.concatenate((maxes_hr_k,
                           maxes_hr_o2,
                           maxes_hr_cr),
                          axis=0)

mins_hr_2 = mins_hr.copy()
maxes_hr_2 = maxes_hr.copy()

#%%

# Metrics calculation for denosing and upscaling
# For K2_O2_Cr7
metrics_df, metrics_all, estimated_images = denoise_and_upscale(imgs_lr,
                                                                imgs_hr,
                                                                blur_m='gaussian',
                                                                blur_k=15,
                                                                upscale='lanczos4',
                                                                labels=strings_elements[27:51])
print(metrics_df)

#%%

# Intensity analysis
intensity_analysis(data_hr_raw, estimated_images, mins_hr, maxes_hr, strings_elements[27:51])

#%%

# Setting paths
path_cv_exp_2 = '../leave_one_material_out/k2o2cr7/'
val_metrics = 'metrics_data_ve.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_ve.pkl'

# Loading metrics
# metrics_relevant are PCC, SSIM, MOC, and NSDS for full-res for MPC
_, _, metrics_relevant = load_metrics_lomo_val_exp(path_cv_exp_2 + val_metrics,
                                                 path_cv_exp_2 + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('CV Experiment K2_O2_Cr7 Statistical Analysis:')
stats_and_plots(metrics_all, metrics_relevant)

#%%

# NaCl
data_lr_na = img_na_short_load.copy()
data_hr_na = img_na_long_load.copy()

data_lr_cl = img_cl_short_load.copy()
data_hr_cl = img_cl_long_load.copy()

#%%

# Normalizing
data_lr_na_nor = normalize_data(data_lr_na)
data_hr_na_nor, mins_hr_na, maxes_hr_na = normalize_data_return_min_max(data_hr_na)

data_lr_cl_nor = normalize_data(data_lr_cl)
data_hr_cl_nor, mins_hr_cl, maxes_hr_cl = normalize_data_return_min_max(data_hr_cl)

imgs_lr = np.concatenate((data_lr_na_nor,
                          data_lr_cl_nor),
                         axis=0)

imgs_hr = np.concatenate((data_hr_na_nor,
                          data_hr_cl_nor),
                         axis=0)

# Concatenating raw HR data for intensity analysis
data_hr_raw = np.concatenate((data_hr_na,
                              data_hr_cl),
                             axis=0)

# Concatenating the min and max values for inverse transform
# of reconstruction normalized images
mins_hr = np.concatenate((mins_hr_na,
                          mins_hr_cl),
                         axis=0)

maxes_hr = np.concatenate((maxes_hr_na,
                           maxes_hr_cl),
                          axis=0)

mins_hr_3 = mins_hr.copy()
maxes_hr_3 = maxes_hr.copy()

#%%

# Metrics calculation for denosing and upscaling
# For NaCl
metrics_df, metrics_all, estimated_images = denoise_and_upscale(imgs_lr,
                                                                imgs_hr,
                                                                blur_m='gaussian',
                                                                blur_k=15,
                                                                upscale='lanczos4',
                                                                labels=strings_elements[51:])
print(metrics_df)

#%%

# Intensity analysis
intensity_analysis(data_hr_raw, estimated_images, mins_hr, maxes_hr, strings_elements[51:])

#%%

# Setting paths
path_cv_exp_3 = '../leave_one_material_out/nacl/'
val_metrics = 'metrics_data_ve.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_ve.pkl'

# Loading metrics
# metrics_relevant are PCC, SSIM, MOC, and NSDS for full-res for MPC
_, _, metrics_relevant = load_metrics_lomo_val_exp(path_cv_exp_3 + val_metrics,
                                                 path_cv_exp_3 + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('CV Experiment NaCl Statistical Analysis:')
stats_and_plots(metrics_all, metrics_relevant)

#%%

# Preparing for testing set
imgs_lr = np.concatenate((data_lr_c_nor,
                          data_lr_o_nor_sand_beads,
                          data_lr_si_nor,
                          data_lr_k_nor,
                          data_lr_o_nor_k2o2cr7,
                          data_lr_cr_nor,
                          data_lr_na_nor,
                          data_lr_cl_nor),
                         axis=0)

imgs_hr = np.concatenate((data_hr_c_nor,
                          data_hr_o_nor_sand_beads,
                          data_hr_si_nor,
                          data_hr_k_nor,
                          data_hr_o_nor_k2o2cr7,
                          data_hr_cr_nor,
                          data_hr_na_nor,
                          data_hr_cl_nor),
                         axis=0)

# Concatenating the min and max values for inverse transform
# of reconstruction normalized images
data_hr_raw = np.concatenate((data_hr_c,
                              data_hr_o_sand_beads,
                              data_hr_si,
                              data_hr_k,
                              data_hr_o_k2o2cr7,
                              data_hr_cr,
                              data_hr_na,
                              data_hr_cl),
                         axis=0)

mins_hr_all = np.array(list(mins_hr_1) + list(mins_hr_2) + list(mins_hr_3))
maxes_hr_all = np.array(list(maxes_hr_1) + list(maxes_hr_2) + list(maxes_hr_3))

# Will be the images for testing set
for_validation_exp = [1, 10, 19, 30, 38, 46, 54, 66]
imgs_lr = imgs_lr[for_validation_exp]
imgs_hr = imgs_hr[for_validation_exp]
data_hr_raw = data_hr_raw[for_validation_exp]

mins_hr_all = mins_hr_all[for_validation_exp]
maxes_hr_all = maxes_hr_all[for_validation_exp]

#%%

# Calculating for different kernel sizes - Metrics and Intensity Analysis
kernel_size = [3, 7, 11, 15]
metrics_df_k = []
for k_ in kernel_size:
    metrics_df, metrics_all, estimated_images = denoise_and_upscale(imgs_lr,
                                                                    imgs_hr,
                                                                    blur_m='gaussian',
                                                                    blur_k=k_,
                                                                    upscale='lanczos4',
                                                                    labels=np.array(strings_elements)[for_validation_exp])

    metrics_df_k.append(np.array(metrics_df.iloc[0]))
    intensity_analysis(data_hr_raw, estimated_images, mins_hr_all, maxes_hr_all, np.array(strings_elements)[for_validation_exp])

metrics_df_k = pd.DataFrame(np.array(metrics_df_k))
metrics_df_k.columns = metrics_df.columns
metrics_df_k.index = kernel_size
print(metrics_df_k)

#%%

# For last kernel size

# Setting paths
path_test = '../src/metrics_final/'
test_metrics = 'metrics_data_t.pkl'
test_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_t.pkl'

# Loading metrics
_, _, metrics_relevant = load_metrics_test(path_test + test_metrics,
                                           path_test + test_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('Testing Set Statistical Analysis:')
stats_and_plots(metrics_all, metrics_relevant)

#%%

# For min max from medians
mins_hr_all = np.array(list(mins_hr_1) + list(mins_hr_2) + list(mins_hr_3))
maxes_hr_all = np.array(list(maxes_hr_1) + list(maxes_hr_2) + list(maxes_hr_3))

maxes_hr_for_median = np.delete(maxes_hr_all, for_validation_exp, 0)
mins_hr_for_median = np.delete(mins_hr_all, for_validation_exp, 0)

mins_hr_validation_exp = mins_hr_all[for_validation_exp]
maxes_hr_validation_exp = maxes_hr_all[for_validation_exp]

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

# labeling O_1 (from sand beads) and O_2 (from K2_O2_Cr7) as O
strings_elements_array_extract_2 = np.array(strings_elements)[for_validation_exp].copy()
strings_elements_array_extract_2[1] = 'O'
strings_elements_array_extract_2[4] = 'O'

# Performing intensity analysis with min max constants that derived from
# the training set data only
mins_med_and_gt = np.concatenate((mins_med[None], mins_hr_validation_exp[None]), axis=0)
maxes_med_and_gt = np.concatenate((maxes_med[None], maxes_hr_validation_exp[None]), axis=0)

#%%

# Calculating for different kernel sizes - Metrics and Intensity Analysis
kernel_size = [3, 7, 11, 15]
metrics_df_k = []
for k_ in kernel_size:
    metrics_df, metrics_all, estimated_images = denoise_and_upscale(imgs_lr,
                                                                    imgs_hr,
                                                                    blur_m='gaussian',
                                                                    blur_k=k_,
                                                                    upscale='lanczos4',
                                                                    labels=strings_elements_array_extract_2)

    metrics_df_k.append(np.array(metrics_df.iloc[0]))
    intensity_analysis(data_hr_raw, estimated_images,
                       mins_hr=mins_med_and_gt,
                       maxes_hr=maxes_med_and_gt,
                       lb=strings_elements_array_extract_2)

metrics_df_k = pd.DataFrame(np.array(metrics_df_k))
metrics_df_k.columns = metrics_df.columns
metrics_df_k.index = kernel_size
print(metrics_df_k)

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
data_hr_o_nor, mins_hr_o_3, maxes_hr_o_3 = normalize_data_return_min_max(data_hr_o)

#%%

imgs_lr = np.concatenate((data_lr_na_nor,
                          data_lr_i_nor,
                          data_lr_o_nor),
                         axis=0)

imgs_hr = np.concatenate((data_hr_na_nor,
                          data_hr_i_nor,
                          data_hr_o_nor),
                         axis=0)

# Concatenating raw HR data for intensity analysis
data_hr_raw = np.concatenate((data_hr_na,
                              data_hr_i,
                              data_hr_o),
                             axis=0)

# Concatenating the min and max values for inverse transform
# of reconstruction normalized images
mins_hr = np.concatenate((mins_hr_na,
                          mins_hr_i,
                          mins_hr_o_3),
                         axis=0)

maxes_hr = np.concatenate((maxes_hr_na,
                           maxes_hr_i,
                           maxes_hr_o_3),
                          axis=0)

mins_hr = mins_hr.copy()
maxes_hr = maxes_hr.copy()

#%%

# Figures that were not included in the analyses due to failed or
# low-quality measurement as describes in the manuscript
images_to_remove = [2, 3, 13, 14, 24, 25, 29, 32]

#%%

imgs_lr = np.delete(imgs_lr, images_to_remove, axis=0)
imgs_hr = np.delete(imgs_hr, images_to_remove, axis=0)
data_hr_raw = np.delete(data_hr_raw, images_to_remove, axis=0)

mins_hr = np.delete(mins_hr, images_to_remove, axis=0)
maxes_hr = np.delete(maxes_hr, images_to_remove, axis=0)

#%%

# Loading file names
files_naio4_all = pickle.load(open('file_naio4.pkl', 'rb'))
files_naio4_all = np.delete(files_naio4_all, images_to_remove, axis=0)

#%%

# Metrics calculation for denosing and upscaling
# For NaIO4
metrics_df, metrics_all, estimated_images = denoise_and_upscale(imgs_lr,
                                                                imgs_hr,
                                                                blur_m='gaussian',
                                                                blur_k=15,
                                                                upscale='lanczos4',
                                                                labels=files_naio4_all)
print(metrics_df)

#%%

# Intensity analysis
intensity_analysis(data_hr_raw, estimated_images, mins_hr, maxes_hr, files_naio4_all)

#%%

# Setting paths
path_validation_experiment = '../naio4_validation_experiment/metrics_validation_experiment/'
val_metrics = 'metrics_data_us.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_us.pkl'

# Loading metrics
# metrics_relevant are PCC, SSIM, MOC, and NSDS for full-res for MPC
_, _, metrics_relevant = load_metrics_lomo_val_exp(path_validation_experiment + val_metrics,
                                                   path_validation_experiment + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('Validation Experiment (NaIO4) Statistical Analysis:')
stats_and_plots(metrics_all, metrics_relevant)
