@echo off
cd /d E:\code\eeg_sample_gmoe
if not exist runs\\seed_sample_gmoe_reg5r1 mkdir runs\\seed_sample_gmoe_reg5r1
D:\software\anaconda3\envs\my_env_pytorch2.5.1\python.exe -u run_loso.py --config configs\seed.yaml --target_subject -1 > runs\seed_sample_gmoe_reg5r1\console.log 2> runs\seed_sample_gmoe_reg5r1\console.err

