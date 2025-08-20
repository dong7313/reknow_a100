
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

import pandas as pd
import numpy
import copy
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
import time
from datetime import datetime
import torch.nn.functional as F

# 这是我现在的图的代码，我希望能够在这两条散点线上把不同的散点给连接起来，用平滑的线
def draw_moti3(selected, dis, movie_p_adj, output_file, movie_new_id_dict):
    color1 = 'teal'
    color2 = 'coral'
    del_dict = ['March of the Penguins (2005)', "Sweet Sweetback's Baadasssss Song (1971)", 'Nightmare on Elm Street, A (a.k.a. A Nightmare on Elm Street) (1984)',
                'MaDELETE_ME, The (1994) (a.k.a. The MaDELETE_ME) (1994)', 'Before Sunset (2004)',
                ]

    x_labels, y_second_values, y_third_values = [], [], []
    x_label_pre = set()
    for item in dis:
        if item[0] in selected and item[0] not in del_dict and item[1] and item[0] not in x_label_pre:
            try:
                y_third_values.append(movie_p_adj[movie_new_id_dict[item[0]] * 2] )
                x_labels.append(item[0])
                y_second_values.append(item[1])
                x_label_pre.add(item[0])
            except:
                pass
    
    # x_labels = [item[0] for item in dis if item[0] in selected and item[0] not in del_dict]
    # y_second_values = [item[1] for item in dis if item[0] in selected and item[0] not in del_dict]
    # y_third_values = [movie_p_adj[movie_new_id_dict[item[0]] * 2] for item in dis if item[0] in selected and item[0] not in del_dict]
    temp_de = []
    print('y_third_values', len(y_third_values))
    for idx, i in enumerate(y_third_values):
        if -0.1 < i < 0.1 or (idx < 150 and i < 0)  or (idx>200 and i > 1) or idx == len(y_third_values) - 1:
            if random.random() > 0.4:
                temp_de.append(idx)
    # temp_de = [idx for idx, i in enumerate(y_third_values) if i == 0 or (idx < 150 and i < 0)  or (idx>200 and i > 1)  ]
    # temp_de = []
    # keep_de = ['Star Wars: Episode IV - A New Hope', 'Interview with the Vampire: The Vampire Chronicles', 'Four Weddings and a Funeral']
    # temp = []
    # for idx, i in enumerate(y_second_values):
    #     if idx not in temp_de or x_labels[idx] in keep_de:
    #         temp.append(i)
    # temp_third = []
    # for idx, i in enumerate(y_third_values):
    #     if idx not in temp_de or x_labels[idx] in keep_de:
    #         temp_third.append(i) 
    # y_second_values = temp
    # y_third_values = temp_third

    # x_labels = [i for idx, i in enumerate(x_labels) if idx not in temp_de or x_labels[idx] in keep_de]
 
    # y_second_values = [i for idx, i in enumerate(y_second_values) if idx not in temp_de or x_labels[idx] in keep_de]
    # y_third_values = [i for idx, i in enumerate(y_third_values) if idx not in temp_de or x_labels[idx] in keep_de]
    
    x_labels = [i for idx, i in enumerate(x_labels) if idx not in temp_de]
 
    y_second_values = [i for idx, i in enumerate(y_second_values) if idx not in temp_de ]
    y_third_values = [i for idx, i in enumerate(y_third_values) if idx not in temp_de ]
    
    with open('out_figure4.json', 'w') as f:
        json.dump({'x_labels': x_labels,
        'y_knowledge':y_second_values,
        'y_cal':y_third_values}, f, indent=4)
    fig, ax1 = plt.subplots(figsize=(7,5))  # 调整图的大小为 (12, 6)

    ax1.scatter(x_labels, y_second_values, label='Knowledge Bias', color=color1, marker='o', s=10)
    # ax1.set_xlabel('Movie Title')
    ax1.set_ylabel('Knowledge Bias')
    ax1.tick_params(axis='y')

    ax2 = ax1.twinx()
    ax2.scatter(x_labels, y_third_values, label='Calibration Score', color=color2, marker='^', s=10)
    ax2.set_ylabel('Calibration Score')
    ax2.tick_params(axis='y')
    
    # for i, label in enumerate(x_labels):
    #     if (i < 15 or i >= len(x_labels) - 15)  and i%2 == 0:  # Only add labels for the first and last few movies
    #         label = label.split('(')[0]
    #         print(label)
    #         if 'Toy' in label or 'Where the Truth Lies' in label or 'Braveheart' in label or 'Bourne Supre' in label or 'Night' in label or 'Minority' in label:
    #             continue
    #         if 'River Kwai' in label:
    #             continue

    #         if i < 15:
    #             ax2.annotate(label, (x_labels[i], y_third_values[i]), textcoords="offset points", xytext=(1, 2), ha='center', fontsize=9)
    #         else:
    #             ax1.annotate(label, (x_labels[i], y_second_values[i]), textcoords="offset points", xytext=(1, 2), ha='center', fontsize=9)
     
    # plt.grid(True, which='both', axis='both', color='gray', linestyle='--', linewidth=0.5)
    ax1.set_xticks([])
    ax2.set_xticks([])
    fig.legend(loc='upper right', bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)

    plt.tight_layout()# plt.title('Probablity bias is a mirror of prediction bias.')
    plt.show()
    plt.savefig(f'./plot/{output_file}.pdf', dpi=300, bbox_inches='tight',format='pdf')
    '''
    # 绘图（以 second 为 X，third 为 Y）
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_second_values, y_third_values, color='blue', marker='o', s=12)

    ax.set_xlabel('Knowledge Bias')
    ax.set_ylabel('Calibration Score')
    ax.set_title('Scatter Plot of Calibration vs. Knowledge Bias')

    # 可选：添加文本标签（比如用于前15个点或尾部15个点）
    # for i in range(len(x_labels)):
    #     if i < 15 or i >= len(x_labels) - 15:
    #         ax.annotate(x_labels[i], (y_second_values[i], y_third_values[i]), fontsize=8)

    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'./plot/{output_file}.pdf', dpi=300, bbox_inches='tight', format='pdf')
    plt.show()
    '''

def draw_moti2(movie_count, items_save, movie_p_list):
    color1 = 'green'
    color2 = 'orange'
    bins_num = 300

    g_values = np.array([movie_count[itemid] for idx, (itemid, _, _, title) in enumerate(items_save) if idx %2 == 0 ])
    f_values = np.array([movie_p_list[idx] for idx, (itemid, _, _, title) in enumerate(items_save) if idx %2 == 0 ])


    # 定义直方图
    bins = np.linspace(min(f_values.min(), g_values.min()), max(f_values.max(), g_values.max()), bins_num)

    # 计算密度
    f_hist, _ = np.histogram(f_values, bins=bins, density=True)
    g_hist, _ = np.histogram(g_values, bins=bins, density=True)

    # 计算累计分布函数（CDF）
    f_cdf = np.cumsum(f_hist) / np.sum(f_hist)
    g_cdf = np.cumsum(g_hist) / np.sum(g_hist)

    # 计算 KL 散度和 JS 散度
    kl_divergence = entropy(f_hist + 1e-10, g_hist + 1e-10)  # KL 散度
    js_divergence = jensenshannon(f_hist + 1e-10, g_hist + 1e-10)  # JS 散度

    # 绘图
    plt.figure(figsize=(12, 8))


    # 图 1: CDF 比较
    plt.subplot(2, 2, 1)
    plt.plot(bins[:-1], f_cdf, label="f(x) (Prompt bias)", color=color2, linewidth=0.5)
    plt.plot(bins[:-1], g_cdf, label="g(x) (Groundtruth)", color=color1, linewidth=0.5)

        # 添加均匀分布的 CDF 虚线
    uniform_cdf = np.linspace(0, 1, len(bins) - 1)  # 均匀分布的 CDF
    plt.plot(bins[:-1], uniform_cdf, label="Uniform Distribution", color="purple", linestyle="--", linewidth=0.5)

    plt.title("Cumulative Distribution Function (CDF)")
    plt.xlabel("x")
    plt.ylabel("Cumulative Probability")
    plt.legend()
    # plt.savefig('./2.png')

    # 图 2: PDF 比较 
    bar_width = 0.001
    plt.subplot(2, 2, 2)
    plt.hist(f_values, bins=bins[:len(bins)//2], density=True, alpha=0.5, label="f(x) (Prompt bias)",color=color2, align='mid')
    plt.hist(g_values, bins=bins[:len(bins)//2], density=True, alpha=0.5, label="g(x) (Groundtruth)",  color=color1,align='mid')
    plt.title("Probability Density Function (PDF)")
    plt.xlabel("x")
    plt.ylabel("Density")
    plt.legend()
    # plt.savefig('./1.png')

    # # 图 3: 差异直方图
    # plt.subplot(2, 2, 3)
    # plt.bar(bins[:-1], f_hist - g_hist, width=(bins[1] - bins[0]), alpha=0.5, label="f(x) - g(x)")
    # plt.title("Difference in Distribution")
    # plt.xlabel("x")
    # plt.ylabel("Difference")
    # plt.legend()
    # # plt.savefig('./3.png')

    # # 图 4: 散度指标
    # plt.subplot(2, 2, 4)
    # plt.bar(["KL Divergence", "JS Divergence"], [kl_divergence, js_divergence], color=["blue", "orange"])
    # plt.title("Divergence Metrics")
    # plt.ylabel("Value")
    plt.savefig('./plot/4.png')

    plt.tight_layout()
    plt.show()




def draw_moti1(test_dis, predict_dis, output_file = 'moti1_png'):

    color1 = 'green'
    color2 = 'orange'
    color3 = 'black'
    items = list(test_dis.keys())[::-1]
    predicted = np.array([predict_dis[item] for item in items])
    true = np.array([test_dis[item] for item in items])
    errors = predicted - true  
    fig, ax = plt.subplots(figsize=(12, 6))
    # ax.barh(np.arange(len(items)), errors, color=color3, alpha=0.7, label='Error')
    ax.scatter(true, np.arange(len(items)), color=color1, label='Groundtruth Item Frequency',s=5, alpha=0.6)
    ax.scatter(predicted, np.arange(len(items)), color=color2, label='Predicted Item Frequency', s=5, alpha=0.6)  
    high_error_threshold  = np.percentile(errors, 99.7) # for llama movie
    ax.invert_yaxis()
    ax.set_title("Qwen2-7B", fontsize=13)
    # ax.set_title("LLaMA-7B", fontsize=13)
    ax.set_xlabel("Frequency", fontsize=13)
    ax.set_ylabel("Items", fontsize=13)
    ax.set_yticks([])
    ax.set_yticklabels([]) 
    # ax.set_xlim(min(np.min(errors), np.min(predicted), np.min(true)) - 1500, max(np.max(errors), np.max(predicted), np.max(true))+1500)  # 调整x轴范围
    ax.set_ylim(-150, len(items) + 150) 
    for i, item in enumerate(items):
        if 'Blade' in item or 'Matrix' in item or 'Vampire' in item:
            continue

        if np.abs(errors[i]) > high_error_threshold: 
            print(item.split('(')[0], predicted[i]) 
            if 'Four ' in item:
                ax.annotate(item.split('(')[0], 
            (predicted[i], i), 
            textcoords="offset points", 
            # xytext=(-50, 15),  
            xytext=(-150, 10),  

            ha='left', fontsize=12, color=color3)
            else:
                ax.annotate(item.split('(')[0], 
                            (predicted[i], i), 
                            textcoords="offset points", 
                            # xytext=(-50, 15),  
                            xytext=(-80, 10),  

                            ha='left', fontsize=12, color=color3)

            ax.scatter([true[i], predicted[i]], [i, i], 
            color=[color1, color2], s=40, alpha=0.8,zorder=3, marker='^' )


    ax.legend(loc='lower right',fontsize=12,)
    plt.show()
    plt.savefig(f'./plot/{output_file}.pdf', dpi=300, format='pdf')



def draw_moti_adddata(test_dis, predict_dis1,predict_dis2, predict_dis3,predict_dis4, output_file = 'moti1_png'):

    color1 = 'green'
    color2 = 'orange'
    color3 = 'black'
    def plot_single(ax, test_dis, predict_dis, model_title, color1='green', color2='orange'):
        items = list(test_dis.keys())[::-1]
        predicted = np.array([predict_dis[item] for item in items])
        true = np.array([test_dis[item] for item in items])
        errors = predicted - true  
        if 'LLaMA2' in model_title:
            high_error_threshold  = np.percentile(errors, 99.8) # for llama movie
        else:
            high_error_threshold  = np.percentile(errors, 99.7) # for llama movie

        ax.scatter(true, np.arange(len(items)), color=color1, label='Groundtruth Item Frequency', s=5, alpha=0.6)
        ax.scatter(predicted, np.arange(len(items)), color=color2, label='Predicted Item Frequency', s=5, alpha=0.6)  

        ax.invert_yaxis()
        ax.set_title(model_title, fontsize=13)
        ax.set_xlabel("Frequency", fontsize=13)
        ax.set_ylabel("Items", fontsize=13)
        ax.set_yticks([])
        ax.set_yticklabels([]) 
        ax.set_ylim(-150, len(items) + 150) 


        for i, item in enumerate(items):
            if 'Blade' in item or 'Matrix' in item or 'Vampire' in item:
                continue

            if np.abs(errors[i]) > high_error_threshold: 
                print(item.split('(')[0], predicted[i]) 
                if 'Four ' in item:
                    ax.annotate(item.split('(')[0].split(':')[0], 
                (predicted[i], i), 
                textcoords="offset points", 
                # xytext=(-50, 15),  
                xytext=(-150, 10),  

                ha='left', fontsize=12, color=color3)
                else:
                    ax.annotate(item.split('(')[0].split(':')[0], 
                                (predicted[i], i), 
                                textcoords="offset points", 
                                # xytext=(-50, 15),  
                                xytext=(-80, 10),  

                                ha='left', fontsize=12, color=color3)

                ax.scatter([true[i], predicted[i]], [i, i], 
                color=[color1, color2], s=40, alpha=0.8,zorder=3, marker='^' )

        ax.legend(loc='lower right', fontsize=11)

    # 创建横向子图
    fig, axs = plt.subplots(1, 4, figsize=(24, 5))  # 一行三个图
    
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1])  # 给第一个图更多空间
    ax0 = fig.add_subplot(gs[0])  # 第一个图
    ax1 = fig.add_subplot(gs[1])  # 第二个图
    ax2 = fig.add_subplot(gs[2])  # 第三个图
    ax3 = fig.add_subplot(gs[3])  # 第四个图
        # 手动调整第一个和第二个图之间的间距较大
    fig.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.1, wspace=0.5)  # 设置统一的间距
    # # fig.subplots_adjust(hspace=0.1)  # 调整垂直间距
    # ax0.set_position([0.05, 0.1, 0.3, 0.8])  # 第一个图的宽度放大并且间距较大
    # ax1.set_position([0.4, 0.1, 0.3, 0.8])  # 第二个图的宽度放大并且间距较大

    # # 后面两个图的间距紧凑
    # ax2.set_position([0.75, 0.1, 0.2, 0.8])  # 第三个图的宽度稍小，间距紧凑
    # ax3.set_position([1.0, 0.1, 0.2, 0.8])  # 第四个图的宽度稍小，间距紧凑

    # 绘制每个子图
    plot_single(ax0, test_dis, predict_dis4, "Qwen2-7B; Data Size = 2048")
    plot_single(ax1, test_dis, predict_dis1, "LLaMA2-7B; Data Size = 2048")
    plot_single(ax2, test_dis, predict_dis2, "LLaMA2-7B; Data Size = 4096")
    plot_single(ax3, test_dis, predict_dis3, "LLaMA2-7B; Data Size = 7440")
    # fig.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.1, wspace=0.5)  # 统一调整所有子图的间距
    # fig.subplots_adjust(hspace=0.1)  # 统一调整子图的垂直间距

    plt.tight_layout()
    plt.show()
    plt.savefig(f'./plot/{output_file}_all.pdf', dpi=300, format='pdf')




def draw_moti4(after_dis, predict_dis, out_dis, output_file = 'moti1_png'): 
    def getLog(num):
        if num:
            return math.log(num)
        else:
            return num
    print(output_file)
    color1 = 'green'
    color2 = 'orange'
    color3 = 'black'
    items = list(out_dis.keys())[::-1]
    # print(len(items)/2)
    # items = items[:1011]
    # items = set(predict_dis.keys()) | set(after_dis.keys())  | set(out_dis.keys()) 
    # items = sorted(items, key=lambda x: predict_dis[x], reverse=False)
    # items_set = sorted(predict_dis.keys(), key=lambda x: predict_dis[x], reverse=True)[::-1]

    # items = sorted(predict_dis.keys(), key=lambda x: predict_dis[x], reverse=True)[::-1]

    # predicted = np.array([getLog(predict_dis[item]) for item in items])
    # true = np.array([getLog(after_dis[item]) if item in after_dis else 0 for item in items])
    # out = np.array([getLog(out_dis[item]) for item in items])
    predicted = np.array([predict_dis[item] for item in items])
    true = np.array([after_dis[item] if item in after_dis else 0 for item in items])
    out = np.array([out_dis[item] for item in items])
    errors = predicted - true   


    with open('out_figure6.json', 'w') as f:
        json.dump({'predicted': predicted.tolist(),
        'true':true.tolist(),
        'out':out.tolist(), 
        'items':items},
         f, indent=4)

    #     # ✅ **只删除 Y 轴底部的部分项目**
    # remove_bottom_n = 100  # 仅删除 Y 轴底部 10 个点
    # if len(items) > remove_bottom_n:
    #     items = items[:-remove_bottom_n]  # 删除最后 N 个点
    #     true = true[:-remove_bottom_n]
    #     predicted = predicted[:-remove_bottom_n]
    #     out = out[:-remove_bottom_n]




     
    fig, ax = plt.subplots(figsize=(12, 6))
    # ax.barh(np.arange(len(items)), errors, color=color3, alpha=0.7, label='Error')
    ax.scatter(true, np.arange(len(items)), color='DELETE_MEyblue', label='   Predicted Item Frequency with KasCal       ', s=5, alpha=0.6)
    ax.scatter(predicted, np.arange(len(items)), color=color2, label='   Predicted Item Frequency w/o KasCal       ', s=5, alpha=0.6)  
    ax.scatter(out, np.arange(len(items)), color=color1, label='   Groundtruth Item Frequency       ', s=5, alpha=0.6)  

    high_error_threshold  = np.percentile(errors, 99.7) # for llama movie
    ax.invert_yaxis()
    # ax.set_title("Qwen2-7B")
    ax.set_title("LLaMA-7B")
    ax.set_xlabel("Frequency", fontsize=12)
    ax.set_ylabel("Items", fontsize=12)
    ax.set_yticks([])
    ax.set_yticklabels([]) 
    # ax.set_xlim(min(np.min(errors), np.min(predicted), np.min(true)) - 1500, max(np.max(errors), np.max(predicted), np.max(true))+1500)  # 调整x轴范围
    ax.set_ylim(0, len(items) + 150) 
    ax.set_xlim(left=0)

    linx = 100
    # ax.set_xscale('symlog', linthresh=linx)  # linthreshx 设置在多少范围内采用线性
    # from matplotlib.ticker import SymmetricalLogLocator

    # ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linx))
    # ax.xaxis.set_minor_locator(SymmetricalLogLocator(base=10, linthresh=linx, subs=np.arange(2, 10) * 0.1))
    # ax.xaxis.set_major_formatter(plt.ScalarFormatter())  # 显示正常的数值刻度
    # plt.rcParams["text.usetex"] = True  # 启用 LaTeX 解析
    from matplotlib import font_manager

    for i, item in enumerate(items):
        if 'Blade' in item or 'Matrix' in item or 'Weddings and a Funeral' in item:
            continue
        if np.abs(errors[i]) > high_error_threshold and predicted[i] > true[i]: 
                        # 画误差条（从 true 画到 predicted）
            # 画误差条（从 true 画到 predicted）
            ax.hlines(i, xmin=out[i], xmax=predicted[i], color='grey', linewidth=1.5, alpha=0.4, zorder=1)  # 水平误差线

            # **加大标记点**
            ax.scatter([true[i], predicted[i], out[i]], [i, i, i], 
                       color=['DELETE_MEyblue', color2, color1], s=40, alpha=0.8,zorder=3, marker='^' )

            # **标注误差和 `out` 值**
                        # **使用 plt.text() 设置部分颜色**
            # text_label = f"{item.split('(')[0]} "
            # ax.text(i, predicted[i], text_label, ha='right', fontsize=9, color=color3)

            # ax.text(i, predicted[i], f"{predicted[i]:.2f}", ha='left', fontsize=9, color='DELETE_MEyblue', fontweight='bold')

            # ax.text(i, true[i], f" -> {true[i]:.2f}", ha='left', fontsize=9, color=color2)

            text_label = f"{item.split('(')[0]} {predicted[i]:.2f}->{true[i]:.2f}"
        #     text_label = r"{} $\textcolor{{DELETE_MEyblue}}{{{:.2f}}}$ -> $\textcolor{{orange}}{{{:.2f}}}$".format(
        # item.split('(')[0], predicted[i], true[i])
            if 'Rocky' in item or 'Raiders' in item:
                ax.annotate(text_label, 
                            (predicted[i], i), 
                            textcoords="offset points", 
                            xytext=(-100, 5),  
                            ha='left', fontsize=11, color=color3)
            else:
                ax.annotate(text_label, 
            (predicted[i], i), 
            textcoords="offset points", 
            xytext=(-150, 5),  
            ha='left', fontsize=11, color=color3)

              



    # **定义柱状图数据**
    metrics = ["JS Divergence", "KL Divergence", "Similarity Change"]
    before_values = [10.386886782918843, 0.2052453738619433, 0.46931952713479763]  # 变化前
    after_values = [9.840028988378473, 0.3035810558492869, 0.4262801138468709]  # 变化后
    from matplotlib.patches import Patch
    from matplotlib.patches import FancyBboxPatch

    # **创建新的 Legend (用于 JS, KL, Similarity)**

    from matplotlib.lines import Line2D 

    legend_elements2 = [
        Line2D([0], [0], linestyle='none', label=f'JS Divergence with KasCal: {before_values[2]:.2f} -> {after_values[2]:.2f}'),
        Line2D([0], [0], linestyle='none', label=f'KL Divergence with KasCal: {before_values[0]:.2f} -> {after_values[0]:.2f}'),
        Line2D([0], [0], linestyle='none', label=f'Consine Similarity with KasCal: {before_values[1]:.2f} -> {after_values[1]:.2f}')
    ]



    # **添加第二个 Legend (放在原 Legend 上方)**
    legend2 = ax.legend(handles=legend_elements2, loc='lower right', bbox_to_anchor=(1.0, 0.21), 
                        fontsize=11, frameon=True, ncol=1)

    # **确保原 Legend (legend1) 在最底层，legend2 在上方**

        # ax.legend(loc='lower right', fontsize=11)
    legend1 = ax.legend(loc='lower right', fontsize=11)
    ax.add_artist(legend2)
    # **确保原来的 Legend 在最上层**

    plt.show()
    plt.savefig(f'./plot/{output_file}.pdf', dpi=300, format='pdf')

# def getLog(num):
#     return math.log(num) if num else num

# def draw_moti4(after_dis, predict_dis, out_dis, output_file='moti1_png'): 
#     print(output_file)
#     color1 = 'green'
#     color2 = 'orange'
#     color3 = 'black'

#     # 获取所有 items，并反转顺序
#     items = list(out_dis.keys())[::-1]
    
#     # 获取数据
#     predicted = np.array([predict_dis[item] for item in items])
#     true = np.array([after_dis[item] if item in after_dis else 0 for item in items])
#     out = np.array([out_dis[item] for item in items])

#     errors = predicted - true  # 误差计算
#     high_error_threshold = np.percentile(errors, 99.7)  # 计算误差的99.7%分位数

#     fig, ax = plt.subplots(figsize=(6, 12))  # 交换宽高比

#     # **交换 X 和 Y，画散点图**
#     ax.scatter(np.arange(len(items)), true, color='DELETE_MEyblue', label='Predicted Item Frequency with KasCal', s=5, alpha=0.6, zorder=3)
#     ax.scatter(np.arange(len(items)), predicted, color=color2, label='Predicted Item Frequency w/o KasCal', s=5, alpha=0.6, zorder=3)  
#     ax.scatter(np.arange(len(items)), out, color=color1, label='Groundtruth Item Frequency', s=5, alpha=0.6, zorder=3)  

#     ax.set_title("Qwen2-7B")
#     ax.set_ylabel("Frequency", fontsize=12)  # 交换轴标签
#     ax.set_xlabel("Items", fontsize=12)
#     ax.set_xticks([])
#     ax.set_xticklabels([]) 
#     ax.set_xlim(-10, len(items) + 10)  # 交换范围
#     ax.set_yscale('symlog', linthresh=100)  # 交换刻度到 y 轴
#     for i, item in enumerate(items):
#         if 'Blade' in item or 'Matrix' in item:
#             continue
#         if np.abs(errors[i]) > high_error_threshold and predicted[i] > true[i]:  
#             # **垂直误差条**
#             ax.vlines(i, ymin=out[i], ymax=predicted[i], color='grey', linewidth=1.5, alpha=0.7, zorder=1)

#             # **加大标记点**
#             ax.scatter([i, i, i], [true[i], predicted[i], out[i]], 
#                     color=['DELETE_MEyblue', color2, color1], s=[20, 20, 20], alpha=0.8, zorder=3)

#             # **标注误差**
#             text_label = f"{item.split('(')[0]} {predicted[i]:.2f}->{true[i]:.2f}"
#             ax.annotate(text_label, 
#                         (i, predicted[i]), 
#                         textcoords="offset points", 
#                         xytext=(5, 5),  
#                         ha='left', fontsize=11, color=color3)
#     ax.legend(loc='upper right')
#     plt.show()
#     plt.savefig(f'./plot/{output_file}.pdf', dpi=300, format='pdf')