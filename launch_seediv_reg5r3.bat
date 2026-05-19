@echo off
cd /d E:\code\eeg_sample_gmoe
if not exist runs\\seediv_sample_gmoe_reg5r3 mkdir runs\\seediv_sample_gmoe_reg5r3
D:\software\anaconda3\envs\my_env_pytorch2.5.1\python.exe -u run_loso.py --config configs\seediv.yaml --target_subject -1 > runs\seediv_sample_gmoe_reg5r3\console.log 2> runs\seediv_sample_gmoe_reg5r3\console.err

