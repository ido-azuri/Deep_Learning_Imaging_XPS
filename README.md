[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25285081.svg)](https://doi.org/10.5281/zenodo.25285081)

# Deep_Learning_Imaging_XPS
Datasets and Code for the Research of Imaging XPS with Deep Learning for the work:

Fast and Detailed X-ray Photoelectron Spectroscopy Imaging from Low Resolution and Obscure Images with Deep Learning

By:  Tatyana Bendikov, Ayelet Vilan, and Ido Azuri 

The repository contains:

-datasets folder with all datasets created for that work, Sand, K2_O2_Cr7, NaCl and NaIO4 datasets, in a pickle file format.

-src folder with main code part applied in that study. 
The folder contains also a folder with the metrics calculation.

-leave_one_material_out is the folder for cross validation with respect to experiment.
The folder contains also folders with the metrics calculation.

-saved_model folder that contains the model weighs that was trained on Sand, K2_O2_Cr7, and NaCl datasets to evaluate the validation experiment NaIO4.

-naio4_validation_experiment folder is the code for validation experiment evaluation.
The folder contains also a folder with the metrics calculation.

-statistical_analysis is the folder with the code for the statistical analysis in that study.

-traditional_methods is the folder contains the code for traditional methods evaluation.

-intensity_analysis folder contains the code for intensity analysis.

For more detailed description, please, find comments and explanations in the code.

Licenses: 
For code: MIT (LICENSE-CODE.md)
For data and media: CC BY 4.0 (LICENSE-DATA.md)

