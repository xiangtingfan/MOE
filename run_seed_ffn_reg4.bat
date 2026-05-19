@echo off
cd /d E:\code\eeg_sample_gmoe
D:\software\anaconda3\envs\my_env_pytorch2.5.1\python.exe run_loso.py --config configs\seed.yaml --target_subject -1 > runs\seed_sample_gmoe_ffn_reg4\train_stdout.log 2> runs\seed_sample_gmoe_ffn_reg4\train_stderr.log
