#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 10:45:26 2026

@author: ido
"""

# Importing packages
import pickle
import pingouin as pg
import matplotlib.pyplot as plt

#%%

# Functions: load_metrics_test, load_metrics_lomo_val_exp, and stats_and_plots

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

    return metrics_1, metrics_2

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

    return metrics_1, metrics_2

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
        Metrics: PCC, SSIM, MOC, NDS.
    metrics_2 : list of lists of the metrics
        PCC, SSIM, MOC, NDS for AVG-POOL and FULL RES

    Returns
    -------
    None. Statistical Analysis and plotting
    '''
    metrics_1_names = ['PCC',
                       'SSIM',
                       'MOC',
                       'NSD']

    metrics_2_names = ['PCC (AVG-POOL and FULL RES)',
                       'SSIM (AVG-POOL and FULL RES)',
                       'MOC (AVG-POOL and FULL RES)',
                       'NSD (AVG-POOL and FULL RES)']

    print('STATISTICAL ANALYSIS')
    idx_metric = 0
    for metric_n in range(0, 2*len(metrics_1_names), 2):
        if idx_metric < 3:
            metric = metrics_1_names[idx_metric]
            p_val = pg.wilcoxon(metrics_1[metric_n], metrics_1[metric_n+1])['p_val']
            rbc = pg.wilcoxon(metrics_1[metric_n], metrics_1[metric_n+1])['RBC']

            plt.boxplot([metrics_1[metric_n], metrics_1[metric_n+1]])
            plt.xticks([1, 2], ['ERC', 'MPE'])
            plt.title(metric)
            plt.show()
            print(metric)
            print('p-value: ', p_val.iloc[0])
            print('RBC: ', rbc.iloc[0])
        else:
            metric = metrics_1_names[idx_metric]
            p_val_1 = pg.wilcoxon(metrics_1[metric_n], metrics_1[metric_n+1])['p_val']
            rbc_1 = pg.wilcoxon(metrics_1[metric_n], metrics_1[metric_n+1])['RBC']

            p_val_2 = pg.wilcoxon(metrics_1[metric_n], metrics_1[metric_n+2])['p_val']
            rbc_2 = pg.wilcoxon(metrics_1[metric_n], metrics_1[metric_n+2])['RBC']

            p_val_3 = pg.wilcoxon(metrics_1[metric_n+1], metrics_1[metric_n+2])['p_val']
            rbc_3 = pg.wilcoxon(metrics_1[metric_n+1], metrics_1[metric_n+2])['RBC']

            plt.boxplot([metrics_1[metric_n], metrics_1[metric_n+1], metrics_1[metric_n+2]])
            plt.title(metric)
            plt.xticks([1, 2, 3], ['ERC', 'GT', 'MPE'])
            plt.show()
            print(metric)
            print('p-value (ref-gt): ', p_val_1.iloc[0])
            print('RBC 1: ', rbc_1.iloc[0])

            print('p-value 2 (ref-test): ', p_val_2.iloc[0])
            print('RBC 2 :', rbc_2.iloc[0])

            print('p-value 3 (gt-test): ', p_val_3.iloc[0])
            print('RBC 3: ', rbc_3.iloc[0])

        idx_metric += 1
        print()

    print('STATISTICAL ANALYSIS (AVG-POOL and FULL-RES)')
    idx_metric = 0
    for metric_n in range(0, 2*len(metrics_2_names), 2):
        metric = metrics_2_names[idx_metric]
        p_val = pg.wilcoxon(metrics_2[metric_n], metrics_2[metric_n+1])['p_val']
        rbc = pg.wilcoxon(metrics_2[metric_n], metrics_2[metric_n+1])['RBC']

        plt.boxplot([metrics_2[metric_n], metrics_2[metric_n+1]])
        if idx_metric < 3:
            plt.xticks([1, 2], ['ERC', 'MPE'])
        else:
            plt.xticks([1, 2], ['GT', 'MPE'])
        plt.title(metric)

        plt.show()
        print(metric)
        print('p-value: ', p_val.iloc[0])
        print('RBC: ', rbc.iloc[0])

        idx_metric += 1
        print()

#%%

# Setting paths
path_test = '../src/metrics_final/'
test_metrics = 'metrics_data_t.pkl'
test_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_t.pkl'

# Loading metrics
metrics_1, metrics_2 = load_metrics_test(path_test + test_metrics,
                                         path_test + test_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('Testing Set Statistical Analysis:')
stats_and_plots(metrics_1, metrics_2)

#%%

# Setting paths
path_cv_exp_1 = '../leave_one_material_out/sio2/'
val_metrics = 'metrics_data_ve.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_ve.pkl'

# Loading metrics
metrics_1, metrics_2 = load_metrics_lomo_val_exp(path_cv_exp_1 + val_metrics,
                                                 path_cv_exp_1 + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('CV Experiment SiO2 Statistical Analysis:')
stats_and_plots(metrics_1, metrics_2)

#%%

# Setting paths
path_cv_exp_2 = '../leave_one_material_out/k2o2cr7/'
val_metrics = 'metrics_data_ve.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_ve.pkl'

# Loading metrics
metrics_1, metrics_2 = load_metrics_lomo_val_exp(path_cv_exp_2 + val_metrics,
                                                 path_cv_exp_2 + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('CV Experiment K2_O2_Cr7 Statistical Analysis:')
stats_and_plots(metrics_1, metrics_2)

#%%

# Setting paths
path_cv_exp_3 = '../leave_one_material_out/nacl/'
val_metrics = 'metrics_data_ve.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_ve.pkl'

# Loading metrics
metrics_1, metrics_2 = load_metrics_lomo_val_exp(path_cv_exp_3 + val_metrics,
                                                 path_cv_exp_3 + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('CV Experiment NaCl Statistical Analysis:')
stats_and_plots(metrics_1, metrics_2)

#%%

# Setting paths
path_validation_experiment = '../naio4_validation_experiment/metrics_validation_experiment/'
val_metrics = 'metrics_data_us.pkl'
val_metrics_avgpool_full_res = 'metrics_data_avgpool_full_res_us.pkl'

# Loading metrics
metrics_1, metrics_2 = load_metrics_lomo_val_exp(path_validation_experiment + val_metrics,
                                                 path_validation_experiment + val_metrics_avgpool_full_res)

# Statistical analysis and plotting
print('Validation Experiment (NaIO4) Statistical Analysis:')
stats_and_plots(metrics_1, metrics_2)
