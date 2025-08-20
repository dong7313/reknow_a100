import sys

import fire
import gradio as gr
import torch
torch.set_num_threads(1)
import transformers
import json
import random
import math
import os
import functools
from matplotlib.lines import Line2D 
import pandas as pd
import numpy
import copy
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from scipy.signal import savgol_filter
import time
from datetime import datetime
import torch.nn.functional as F
from pathlib import Path 
from matplotlib import font_manager as fm
# ① 把 4 个字形都注册（路径可自行调整）
font_dir = Path.home() / ".local/share/fonts"
for fname in ["Times.TTF", "Timesbd.TTF", "Timesi.TTF", "Timesbi.TTF"]:
    fm.fontManager.addfont(str(font_dir / fname))

# ② 设置默认字体
plt.rcParams['font.family'] = 'serif'          # 先声明使用 serif
plt.rcParams['font.serif']  = ['Times New Roman']  # 候选列表首位写上 Times New Roman
plt.rcParams.update({'font.size': 16})  # 统一设置全局字体大小
# Fig 1

def draw_moti3():
    fontsize = 16
    color1 = 'teal'
    color2 = 'coral'
    with open('out_figure4.json', 'r') as f:
        test_data = json.load(f)
    x_labels, y_second_values, y_third_values = test_data['x_labels'], test_data['y_knowledge'], test_data['y_cal']

    # 平滑 Knowledge Bias 曲线
    # window_length 必须为奇数且小于数据长度，可以根据数据量调整
    if len(y_second_values) >= 7:
        y_second_smooth = savgol_filter(y_second_values, window_length=7, polyorder=2)
    else:
        y_second_smooth = y_second_values

    fig, ax1 = plt.subplots(figsize=(7,5))
    # 折线+点
    # ax1.plot(x_labels, y_second_smooth, label='Knowledge Bias', color=color1, linewidth=2)
    # ax1.scatter(x_labels, y_second_values, color=color1, marker='o', s=20, alpha=0.7)
    
    ax1.plot(x_labels, y_second_values, marker='o',  color=color1, markersize=5, linewidth=0.8, label = 'Knowledge Bias')

    
    ax1.set_ylabel('Knowledge Bias', fontsize=fontsize)
    ax1.tick_params(axis='y', labelsize=10)
    ax1.tick_params(axis='x', labelsize=10)

    ax2 = ax1.twinx()
    ax2.scatter(x_labels, y_third_values, label='Alignment Weight', color=color2, marker='^', s=15)
    ax2.set_ylabel('Alignment Weight', fontsize=fontsize)
    ax2.tick_params(axis='y', labelsize=10)
    ax1.set_xticks([])
    ax2.set_xticks([])

    # 图例往中间挪
    fig.legend(
        loc='upper right',
        bbox_to_anchor=(0.9, 1),  # 横坐标从0.85改成0.7
        bbox_transform=ax1.transAxes,
        fontsize=15
    )
    plt.tight_layout()
    plt.show()
    plt.savefig(f'./plot/moti3.pdf', dpi=300, bbox_inches='tight', format='pdf')

def draw_moti4(output_file = 'llama'): 
    fontsize = 16
    color1 = 'green'
    color2 = 'orange'
    color3 = 'black'
    with open('out_figure5.json', 'r') as f:
        test_data = json.load(f)
    predicted, true, out, items = test_data['predicted'], test_data['true'], test_data['out'], test_data['items']
    predicted = np.array(predicted)
    true = np.array(true)
    out = np.array(out)
    errors = predicted - true   
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(true, np.arange(len(items)), color='DELETE_MEyblue', label='   Predicted Item Frequency with ReKnow       ', s=5, alpha=0.6)
    ax.scatter(predicted, np.arange(len(items)), color=color2, label='   Predicted Item Frequency w/o ReKnow       ', s=5, alpha=0.6)  
    ax.scatter(out, np.arange(len(items)), color=color1, label='   Groundtruth Item Frequency       ', s=5, alpha=0.6)  

    high_error_threshold  = np.percentile(errors, 99.7)
    ax.invert_yaxis()
    ax.set_title("Backbone : LLaMA-7B", fontsize=20)
    # ax.set_title("Backbone : Qwen2-7B", fontsize=20)
    ax.set_xlabel("Item Frequency", fontsize=18)
    ax.set_ylabel("Items", fontsize=18)
    ax.set_yticks([])
    ax.set_yticklabels([]) 
    ax.set_ylim(0, len(items) + 150) 
    ax.set_xlim(left=0)
    ax.tick_params(axis='x', labelsize=14)
    ax.tick_params(axis='y', labelsize=14)

    for i, item in enumerate(items):
        if 'Blade' in item or 'Matrix' in item or 'Weddings and a Funeral' in item:
            continue
        if np.abs(errors[i]) > high_error_threshold and predicted[i] > true[i]: 
            ax.hlines(i, xmin=out[i], xmax=predicted[i], color='grey', linewidth=1.5, alpha=0.4, zorder=1)
            ax.scatter([true[i], predicted[i], out[i]], [i, i, i], 
                       color=['DELETE_MEyblue', color2, color1], s=40, alpha=0.8, zorder=3, marker='^' )
            text_label = f"{item.split('(')[0]} {predicted[i]}->{true[i]}"
            if 'Rocky' in item or 'Raiders' in item:
                ax.annotate(text_label, (predicted[i], i), textcoords="offset points", xytext=(-80, 5),  
                            ha='left', fontsize=fontsize, color=color3)
            elif 'Lord of the Rings: The Fellows' in item:
                ax.annotate(text_label, (predicted[i], i), textcoords="offset points", xytext=(-50, 5),  
                            ha='left', fontsize=fontsize, color=color3)               
            elif 'Interview with the Vamp' in item:
                ax.annotate(text_label, (predicted[i], i), textcoords="offset points", xytext=(-370, 5),  
                            ha='left', fontsize=fontsize, color=color3)   
            else:
                ax.annotate(text_label, (predicted[i], i), textcoords="offset points", xytext=(-150, 5),  
                            ha='left', fontsize=fontsize, color=color3)

    metrics = ["JS Divergence", "KL Divergence", "Similarity Change"]
    before_values = [10.386886782918843, 0.2052453738619433, 0.46931952713479763]
    after_values = [9.840028988378473, 0.3035810558492869, 0.4262801138468709]
    legend_elements2 = [
        Line2D([0], [0], linestyle='none', label=f'JS Divergence with ReKnow: {before_values[2]:.2f} -> {after_values[2]:.2f}'),
        Line2D([0], [0], linestyle='none', label=f'KL Divergence with ReKnow: {before_values[0]:.2f} -> {after_values[0]:.2f}'),
        Line2D([0], [0], linestyle='none', label=f'Consine Similarity with ReKnow: {before_values[1]:.2f} -> {after_values[1]:.2f}')
    ]
    # legend2 = ax.legend(handles=legend_elements2, loc='lower right', bbox_to_anchor=(1.0, 0.21), 
    #                     fontsize=fontsize, frameon=True, ncol=1)
    legend1 = ax.legend(loc='lower right', fontsize=fontsize)
    # ax.add_artist(legend2)
    plt.show()
    plt.savefig(f'./plot/{output_file}.pdf', dpi=300, format='pdf')


if __name__ == '__main__':
    # fire.Fire()
    draw_moti3()
    # draw_moti4()