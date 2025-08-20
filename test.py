import sys

import fire
import gradio as gr
import torch
torch.set_num_threads(1)
import transformers
import json
import math
import os
import functools
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from peft import PeftModel
from transformers import GenerationConfig,  LlamaTokenizer
from transformers import LlamaForCausalLM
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
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass


def test1():
    '''判断我的train.csv和test.csv到底像不像'''
            # self.train_dis = np.array([float(v) / float(self.data_transaction) for k,v in self.pop_items.items()])


def test2():
    '''检测一下丢token的问题，现在还是丢token'''
    result_file = './movie_result/multi/movie_50_10240_seq_base_6_0.0_0.5_cal.json'

    with open(result_file, 'r') as f:
        results = json.load(f)
    output_token = set()
    for item in results:
        for ids in item['real_ids']:
            output_token.add(ids[1])
    print(len(output_token))

    #
    item_file = './item_distribution/0_1024_50/item_id.json'
    my_token = set()
    with open(item_file, 'r') as f:
        results = json.load(f)
    for item in results:
        # print(item)/
        my_token.add(item[1][0])
        my_token.add(item[3][0])
    
    print(len(my_token))
    drop_tokens = output_token - my_token
    print(len(drop_tokens))


def test3(item_path, training_path, output_itemid_dir, 
                        output_logits_dir, output_pro_dir):
    #另外保存一份，能够直接对应电影名称和其出现概率的文件


    with open(output_itemid_dir, 'r') as json_file:
        items_save = json.load(json_file)  

    items_save_ = []
    for id, tokens_ids, tokens, tokens_ids_, tokens_, movie in items_save:
        items_save_.append([id, tokens_ids, tokens, movie])
        items_save_.append([id, tokens_ids_, tokens_, movie])
    items_save = items_save_


    # train distribution
    if not os.path.exists(os.path.join(os.path.dirname(output_itemid_dir), 'movie_count.json')):
        df = pd.read_csv(training_path)
        print('load ')
        df['history_movie_id'] = df['history_movie_id'].apply(eval)
        movie_id_list = [movie_id for sublist in df['history_movie_id'] for movie_id in sublist]
        movie_count = Counter(movie_id_list)
        movie_len = sum([v for k, v in movie_count.items()])
        movie_count = {id:float(movie_count[id]) / float(movie_len) for id, _, _, title in items_save}
        with open(os.path.join(os.path.dirname(output_itemid_dir), 'movie_count.json'), 'w') as json_file:
            json.dump(movie_count, json_file, indent=4)

    with open(os.path.join(os.path.dirname(output_itemid_dir), 'movie_count.json'), 'r') as json_file:
        movie_count = json.load(json_file)  
    # load and adj
    with open(os.path.join(os.path.dirname(output_itemid_dir), 'logits_all.json'), 'r') as json_file:
        rt_logits_frame = json.load(json_file) 
    with open(os.path.join(os.path.dirname(output_itemid_dir), 'probability_all.json'), 'r') as json_file:
        rt_p_frame = json.load(json_file)  
    # movie_p_list = [functools.reduce(lambda x, y: x + y, movie) / len(movie) for movie in rt_p_frame]
    # movie_logits_list = [functools.reduce(lambda x, y: x + y, movie) / len(movie) for movie in rt_logits_frame]
    movie_p_list = [functools.reduce(lambda x, y: x + math.log(y), movie) / len(movie) for movie in rt_p_frame
                        ]
    movie_p_list2 = [functools.reduce(lambda x, y: x + y, movie) / len(movie) for movie in rt_p_frame
                    ]
    output = []
    fillnum = -100
    for idx, (id, tokens_ids, tokens, movie) in enumerate(items_save):
        if idx % 2 == 0:
          
                
            output.append([idx, movie, movie_p_list[idx], math.log(movie_count[id]) if movie_count[id] else fillnum, rt_p_frame[idx]])
    with open(os.path.join(os.path.dirname(output_itemid_dir), 'output.json'), 'w') as json_file:
        json.dump(output, json_file, indent=4)
    print(len(rt_p_frame), len(movie_count))









def test4():
    working_dir = './item_distribution/qwen_movie/'
    working_dir = './item_distribution/0_1024_50/'
    with open(os.path.join(working_dir,'dis.json'), 'r') as json_file:
        dis = json.load(json_file)
    dis = sorted(dis, key = lambda x:x[1], reverse = True)
    topk = int(len(dis) * 0.001)

    selected = [i[0] for i in dis[:topk] + dis[-topk:]]
    file1 = 'movie_result/qwen_movie/movie_50_1024_seq_constrain_base_4_0.0_20_50.json'
    file1 = 'movie_result/qwen_movie/movie_50_2048_seq_constrain_base_4_1.0_20_80_lpinf.json'
    file2 = 'movie_result/qwen_movie/movie_50_1024_base_base_4_0.0_20_80.json'

    file1 = 'movie_result/multi/movie_50_2048_seq_constrain_base_4_1.0_20_80_lpinf.json'
    file1 = 'movie_result/multi/movie_50_2048_seq_constrain_base_4_1.0_20_80_lpinf.json'
    file2 = 'movie_result/multi/movie_50_2048_base_base_4_0.0_20_50.json'
    test_data1 = json.load(open(file1, 'r'))
    # file1.close()
    test_data2 = json.load(open(file2, 'r'))
    # file2.close()


    print(selected)
    for i,_ in enumerate(test_data1):
        # if i in [31,73]:
        #     continue
        if test_data1[i]['predict'][0].split('\"')[1] in selected:
            # print(test_data1[i])
            if test_data2[i]['predict'][0].split('\"')[1] not in selected:
                print(i)
                print(test_data1[i])
                print(test_data2[i])
                # break
                # print(test_data2[i]['predict'])
                # print(test_data1[i]['predict'])
                # print('\n')
    
from collections import defaultdict

def test5():
    def get_hash(x):
        x = [str(_) for _ in x]
        return '-'.join(x)


    # movie_llama
    cur_dir = '0_1024_50'
    sasrec_dir = './data/comp_exp/exp/movie/1024/sasrec/test_5000_with_predict_bak.json'

    # movie_qwen
    cur_dir = 'qwen_movie'
    sasrec_dir = './data/comp_exp/exp/movie/1024/sasrec/test_5000_with_predict_bak.json'

    # game_llama
    cur_dir = 'game_llama/0_2048_50_game_llama'
    sasrec_dir = './data/comp_exp/exp/game/1024/sasrec/test_5000_with_predict.json'

    # # # game_qwen
    # cur_dir = 'qwen_game'
    # sasrec_dir = './data/comp_exp/exp/game/1024/sasrec/test_5000_with_predict.json'




    with open('item_distribution/' + cur_dir + '/token_adj_p.json', 'r') as f:
        token_adj_p = json.load(f)
    with open('item_distribution/' + cur_dir + '/item_id.json', 'r') as f:
        item_ids = json.load(f)
    with open(sasrec_dir, 'r') as f:
        sasrec = json.load(f)
    print(sasrec.keys())

    fre_sasrec = defaultdict(int)
    for k,v in sasrec['item_id_list'].items():
        for rec in v:
            fre_sasrec[eval(rec)] += 1

    
    token_adj_p_sas = copy.deepcopy(token_adj_p)
    for idx, (id, tokens_ids_, tokens_, _, _, movie) in enumerate(item_ids):
        if idx in fre_sasrec:
            if cur_dir == 'game_llama/0_2048_50_game_llama':
                tokens_ids_ = [376] + tokens_ids_
            for token_idx, token in enumerate(tokens_ids_):
                prefix_idx = get_hash(tokens_ids_[:token_idx])
                # print(prefix_idx, [376] + tokens_ids_)
                token_adj_p_sas[prefix_idx][str(token)] += fre_sasrec[idx]

    # print(token_adj_p_sas)

    for k,v in token_adj_p_sas.items():
        sum_v = float(sum(v.values()))
        if sum_v:
            for token,value in v.items():
                token_adj_p_sas[k][token] = float(value) / sum_v

            

    with open(os.path.join('item_distribution/', cur_dir, 'sas_token_adj_p.json'), 'w') as json_file:
        json.dump(token_adj_p_sas, json_file, indent=4)

if __name__ == '__main__':
    # test2()
    # test3(item_path = "./data/movie/movies.dat",
    #        training_path="./data/movie/train.csv", output_itemid_dir= "./item_distribution/0_1024_50/item_id.json", 
    #                     output_logits_dir="./item_distribution/0_1024_50/logits_all.json", output_pro_dir="./item_distribution/0_1024_50/probability_all.json")

    test5()