@echo off
cd /d E:\code\eeg_sample_gmoe
D:\software\anaconda3\envs\my_env_pytorch2.5.1\python.exe run_loso.py --config configs\seediv.yaml --target_subject -1 > runs\seediv_sample_gmoe_ffn_reg4\train_stdout.log 2> runs\seediv_sample_gmoe_ffn_reg4\train_stderr.log
