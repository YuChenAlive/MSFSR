> # MSFSR

Official implementation of “MSFSR: Multi-Scale Window Scheduling and Frequency-Aware Spectral Fusion for Remote Sensing Image Super-Resolution”


## 1. Overview

MSFSR is a Transformer-based super-resolution method designed for remote sensing imagery.
Key components include: (i) **[Multi-scale window scheduling / SMWS]**, (ii) **[multi-scale shallow feature extraction]**, and (iii) **[frequency-aware spectral feature fusion with FFT + focal frequency loss]**.

![1768670383458](image/README/1768670383458.png "MSFSR")


## Training

Our experiments are conducted based on the **KAIR** framework. You can download [KAIR](https://github.com/cszn/KAIR) and train MSFSR by integrating our model definition file and configuration files into your KAIR workspace.


## Testing

```bash
python main_test_MSFSR.py ^
--task classical_sr ^
--scale 4 ^
--training_patch_size 64 ^
--model_path "model_zoo/MSFSR/MSFSR_ClassicalSR_X4_64.pth" ^
--save_dir result_image ^
--folder_lq datasets/AID/test/LR/x4 ^
--folder_gt datasets/AID/test/HR ^
--window_size "8,16,32,32,16,8" ^
--use_mspconv_shallow ^
--replace_conv_layers "1,1,1,1,1,1" ^
--use_ffb_tail ^
--use_resi_agg ^
--dataset_name AID

```
