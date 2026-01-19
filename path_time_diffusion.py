
from __future__ import annotations
import math, argparse, pathlib, pickle
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
def compute_log1p_bounds(min_time, max_time):
    min_log = math.log1p(min_time)
    max_log = math.log1p(max_time)
    return min_log, max_log

def normalize_log1p_time(t, min_log, max_log):
    log_t = torch.log1p(t)
    return 2 * (log_t - min_log) / (max_log - min_log) - 1
class PathTimeTokenizer:
    def __init__(self,
                 max_path_id: int = 1511,
                 num_time_bins: int = 256,
                 max_time: float = 3600.0):
        self.num_time_bins = num_time_bins
        self.max_time = max_time
        self.time_bins = np.logspace(np.log10(1.0), np.log10(max_time), num=255)
        self.road_offset = 0
        self.time_offset = self.road_offset + max_path_id + 1
        self.vocab_size = self.time_offset + num_time_bins
        
class PathTimeDataset(Dataset):
    def __init__(self, paths_csv: str, times_csv: str,
                 block_size: int = 16,
                 normalize_time: bool = True):
        self.block = block_size = int(block_size)
        self.normalize_time = normalize_time

        df_p = pd.read_csv(paths_csv, header=None, dtype=str)
        df_t = pd.read_csv(times_csv, header=None, dtype=str)

        path_list, time_list, attn_list, start_time_list = [], [], [], []
        all_dts = []
        skipped = 0

        for pstr, tstr in zip(df_p[0], df_t[0]):
            if pd.isna(pstr) or pd.isna(tstr):
                skipped += 1; continue
            roads = pstr.strip().split(); times = tstr.strip().split()
            if roads and roads[-1] == '0':
                roads = roads[:-1]
            if not roads or len(times) != len(roads) + 1:
                skipped += 1; continue
            try:
                road_ids = list(map(int, roads))
                dts = list(map(float, times[1:]))
            except ValueError:
                skipped += 1; continue

            all_dts.extend(dts)
            start_time_val = float(times[0])

            nblk = len(road_ids) // block_size
            for i in range(nblk):
                seg = slice(i * block_size, (i + 1) * block_size)
                r_seg = road_ids[seg]
                t_seg = dts[seg]

                path_list.append(r_seg)
                time_list.append(t_seg)
                attn_list.append([1] * block_size)
                start_time_list.append(start_time_val)

        # # to tensor（ __getitem__ ）
        self.path_blocks = torch.tensor(path_list, dtype=torch.long)             # [N, L]
        self.time_blocks = torch.tensor(time_list, dtype=torch.float32)          # [N, L]
        self.attn = torch.tensor(attn_list, dtype=torch.long)                    # [N, L]
        self.start_times = torch.tensor(start_time_list, dtype=torch.float32).unsqueeze(1)  # [N, 1]

        self.min_time = min(all_dts)
        self.max_time = max(all_dts)
        self.min_log, self.max_log = compute_log1p_bounds(self.min_time, self.max_time)

    def __len__(self):
        return len(self.path_blocks)

    def __getitem__(self, idx):
        norm_time = normalize_log1p_time(self.time_blocks[idx], self.min_log, self.max_log)
        return {
            "path_ids": self.path_blocks[idx],
            "time_values": norm_time,
            "attn_mask": self.attn[idx],
            "start_time": self.start_times[idx],
        }

    def get_time_stats(self):
        return self.min_log, self.max_log


# class PathTimeDataset(Dataset):
# def __init__(self, paths_csv: str, times_csv: str,
# tokenizer: PathTimeTokenizer,
# block_size: int = 16,
# normalize_time: bool = True):
# self.tok = tokenizer
# self.block = block_size
# block_size = 16
# self.normalize_time = normalize_time
# block_size = int(block_size) if isinstance(block_size, str) else block_size
# self.start_times = []

# df_p = pd.read_csv(paths_csv, header=None, dtype=str)
# df_t = pd.read_csv(times_csv, header=None, dtype=str)

# self.path_blocks, self.time_blocks, self.attn = [], [], []
# # all_dts = [] # mean/std
# skipped = 0

# for pstr, tstr in zip(df_p[0], df_t[0]):
# if pd.isna(pstr) or pd.isna(tstr):
# skipped += 1; continue
# roads = pstr.strip().split(); times = tstr.strip().split()
# if roads and roads[-1] == '0':
# roads = roads[:-1]
# if not roads or len(times) != len(roads)+1: # first ts absolute
# skipped += 1; continue
# try:
# road_ids = list(map(int, roads))
# dts = list(map(float, times[1:])) # delta_t
# except ValueError:
# skipped += 1; continue

# all_dts.extend(dts)
# # start_time_val = float(times[0]) # for
# # # block （ encode time to token）
# nblk = len(road_ids) // block_size
# for i in range(nblk):
# seg = slice(i * block_size, (i + 1) * block_size)
# r_seg = road_ids[seg]
# t_seg = dts[seg]
# self.path_blocks.append(torch.tensor(r_seg, dtype=torch.long))
# self.time_blocks.append(torch.tensor(t_seg, dtype=torch.float32))
# self.attn.append(torch.ones(block_size, dtype=torch.long))
# # self.start_times.append(torch.tensor(start_time_val, dtype=torch.float32)) # start_time

# self.min_time = min(all_dts)
# self.max_time = max(all_dts)
# self.min_log, self.max_log = compute_log1p_bounds(self.min_time, self.max_time)
# def __len__(self):
# return len(self.path_blocks)
# def __getitem__(self, idx):
# raw_time = self.time_blocks[idx]
# norm_time = normalize_log1p_time(raw_time, self.min_log, self.max_log)
# start_time = self.start_times[idx].unsqueeze(0) # shape: [1]
# return {
# "path_ids": self.path_blocks[idx],
# "time_values": norm_time,
# "attn_mask": self.attn[idx],
# "start_time": start_time, #
# }

# def get_time_stats(self):
# return self.min_log, self.max_log
