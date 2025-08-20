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
from draw import *
try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass


class LLM_item_est:
    def __init__(self, base_model, lora_weights, item_path, load_8bit=False
                 ):
        if 'llama' in base_model:
            self.tokenizer = LlamaTokenizer.from_pretrained(base_model)
            self.model = LlamaForCausalLM.from_pretrained(
                base_model,
                load_in_8bit=load_8bit,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            self.model = PeftModel.from_pretrained(
                self.model,
                lora_weights,
                torch_dtype=torch.float16,
                device_map={'': 0}
                )
            self.model.config.pad_token_id = self.tokenizer.pad_token_id = 0  # unk
            self.model.config.bos_token_id = 1
            self.model.config.eos_token_id = 2

        elif 'Qwen' in base_model:

            self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                lora_weights,  # 从 lora_weights 加载 tokenizer
                padding_side="left",
                use_fast=False,
                trust_remote_code=True,
            )

            # 检查并添加 pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})  # 添加 pad_token
                self.tokenizer.pad_token = '[PAD]'  # 设置 pad_token

            # 加载模型
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                device_map='auto',
                trust_remote_code=True,
            )
            if 'qwen_game_5000_2048_1e3_8bit_50' in lora_weights:
                self.model.resize_token_embeddings(151646)
            elif 'qwen_movie_5000_2048_1e3_8bit_50' in lora_weights:
                self.model.resize_token_embeddings(151646)

            # 加载 LoRA 权重
            self.model = PeftModel.from_pretrained(
                self.model,
                lora_weights,
)

        # self.tokenizer = LlamaTokenizer.from_pretrained(base_model)

        # self.model = LlamaForCausalLM.from_pretrained(
        #     base_model,
        #     load_in_8bit=load_8bit,
        #     torch_dtype=torch.float16,
        #     device_map="auto",
        # )
        # self.model = PeftModel.from_pretrained(
        #     self.model,
        #     lora_weights,
        #     torch_dtype=torch.float16,
        #     device_map={'': 0}
        # )
        self.tokenizer.padding_side = "left"

        if torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        # unwind broken decapoda-research config
        self.model.config.pad_token_id = self.tokenizer.pad_token_id = 0  # unk
        self.model.config.bos_token_id = 1
        self.model.config.eos_token_id = 2

        if not load_8bit:
            self.model.half()  # seems to fix bugs for some users.

        self.model.eval()
        if torch.__version__ >= "2" and sys.platform != "win32":
            self.model = torch.compile(self.model)
        self.instruction = "Given a list of movies the user has watched before, please recommend a new movie that the user likes to the user.",

        self.zero_prompt = f"""Below is an instruction that describes a taDELETE_ME. Write a response that appropriately completes the request.  

### Instruction:
{self.instruction}

### Response:
    \""""
        self.prompt_len = len(self.tokenizer.encode(self.zero_prompt, return_tensors = 'pt').to(self.device)[0])


        self.temperature=0
        self.top_p=0.9
        self.top_k=40
        self.num_beams=4
        self.max_new_tokens=128
        self.top_k_token = 5

    def get_movies_list(self, item_path):
        if 'movies.dat' in item_path:
            f = open(item_path, 'r', encoding='ISO-8859-1')
            movies = f.readlines()
            movie_names = [_.split('::')[1] for _ in movies]
            movie_ids = [_.split('::')[0] for _ in movies]
            movie_dict = dict(zip(movie_ids, movie_names))
            id_mapping = dict(zip(movie_ids, range(len(movie_ids))))
        return movie_dict


    def get_movie_tokens(self, movie, inf_type):
        if 'movie' in inf_type:
            tokens_ids = self.tokenizer.encode(self.zero_prompt  + movie , return_tensors = 'pt').to(self.device)[0][self.prompt_len:].tolist()
        else:
            tokens_ids = self.tokenizer.encode(self.zero_prompt  + movie , return_tensors = 'pt').to(self.device)[0][self.prompt_len:].tolist()

        tokens = self.tokenizer.convert_ids_to_tokens(tokens_ids)
        # tokens_ids_ = self.tokenizer.encode(movie, return_tensors = 'pt').to(self.device)[0][1:].tolist()[:-1] + [5513, 2]
        # tokens_ = self.tokenizer.convert_ids_to_tokens(tokens_ids_)
        tokens_ids_ = [10000000]
        tokens_ = ['none']
        return (tokens_ids, tokens), (tokens_ids_, tokens_)





    def get_games_list(self, item_path):
        with open(item_path, 'r') as json_file:
            game_dict = json.load(json_file)
        return game_dict
    
    def score_seq_est(self, item_path, output_itemid_dir, start_idx, end_idx, run_idx, 
                        output_logits_dir, output_pro_dir, save_file = True,
                        top_p=1, top_k=4, num_beams=3,
                        num_return_sequences=3, max_new_tokens=40, stream_output=False,
                        temperature=1, do_sample=False, character_list=None, **kwargs):

        # decode and save titles 
        os.makedirs(os.path.dirname(output_itemid_dir), exist_ok=True)
        if  os.path.exists(output_itemid_dir):
            if 'game' in item_path:
                items_save = []
                item_dict = self.get_games_list(item_path)
                id = 0
                for  movie,_ in item_dict.items():
                    # if movie != "Tom Clancy's The Division - Xbox One":
                    #     continue

                    (tokens_ids, tokens), (tokens_ids_, tokens_) = self.get_movie_tokens(movie, item_path)
                    if 'qwen' in output_itemid_dir:
                        items_save.append([id, [330] + tokens_ids + [1], tokens, tokens_ids_, tokens_, movie])
                    else:
                        items_save.append([id, [376] + tokens_ids + [29908, 2], tokens, tokens_ids_, tokens_, movie])
                    id += 1

            else:
                items_save = []
                item_dict = self.get_movies_list(item_path)
                i = 0
                for id, movie in item_dict.items():
                    # if movie != 'Seven (a.k.a. Se7en) (1995)':
                    #     continue
                    (tokens_ids, tokens), (tokens_ids_, tokens_) = self.get_movie_tokens(movie, item_path)
                    if 'qwen' in output_itemid_dir:
                        items_save.append([i, [330] + tokens_ids[:-1] + [9940, 151643], tokens, tokens_ids_, tokens_, movie])
                    else:
                        items_save.append([i, [376] + tokens_ids[:-1] + [5513, 2], tokens, tokens_ids_, tokens_, movie])

                    i += 1
            with open(output_itemid_dir, 'w') as json_file:
                json.dump(items_save, json_file, indent=4)
        with open(output_itemid_dir, 'r') as json_file:
            items_save = json.load(json_file)
        

        working_dir = os.path.dirname(output_itemid_dir)
        with open(working_dir + '/dis.json', 'r') as json_file:
            dis = json.load(json_file)
        topk = int(len(dis) * 0.05)
        selected = set(i[0] for i in dis[:topk] + dis[-topk:])
        print('selected calibration set:', len(selected))



        # inference
        inputs = self.tokenizer(self.zero_prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)       
        rt_logits_frame = []
        for _, movie_idx, tokens, movie_idx_, tokens_, movie in items_save:
            rt_logits_frame.append([.0 for id in movie_idx])
            rt_logits_frame.append([.0 for id in movie_idx_])  #不再加入第二种
        rt_p_frame = [i for i in rt_logits_frame]

    
        #
        now = datetime.now()
        formatted_time = now.strftime("%Y-%m-%d %H:%M:%S")
        print("Start inference at:", formatted_time)


        for movie_idx, (_, movie, tokens, movie_idx_, tokens_, title) in enumerate(items_save):
            if start_idx != -1 and end_idx != -1:
                if movie_idx < int(start_idx) or movie_idx > int(end_idx):
                    continue
            if title not in selected:
                continue
            for idx, movieidx1 in enumerate([movie, movie_idx_]):
                if idx == 1:
                    continue
                
                for char_idx, char_id in enumerate(movieidx1):
            
                    
                    prefix_ids =  torch.tensor(movie[:char_idx]).to(self.device)
                    combined_input_ids = torch.cat([input_ids[0], prefix_ids], dim=0)
                    combined_input_ids = input_ids if char_idx == 0 else combined_input_ids.unsqueeze(0)
                    generation_config = GenerationConfig(
                        temperature=self.temperature,
                        top_p=self.top_p,
                        top_k=self.top_k,
                        num_beams=self.num_beams,
                        num_return_sequences=self.num_beams,
                        **kwargs,
                    )

                    with torch.no_grad():
                        generation_output = self.model.generate(
                            input_ids=combined_input_ids,
                            generation_config=generation_config,
                            return_dict_in_generate=True,
                            output_scores=True,
                            max_new_tokens=self.max_new_tokens,
                            # use_cache=True,
                            # pad_token_id=self.tokenizer.eos_token_id
                        )

                    # get next token probablity
                    logits = generation_output.scores[0][0]  
                    softmax_probs = F.softmax(logits, dim=-1)
                    top_probs, top_indices = torch.topk(softmax_probs, k=self.top_k_token)
                    top_token_model = []

                    # # see the top 5 choice
                    # for i in range(5):
                    #     top_token_id = top_indices[i].item()  
                    #     top_token = self.tokenizer.decode([top_token_id]) 
                    #     top_probability = top_probs[i].item()  
                    #     print(f"Rank {i+1}: Token ID = {top_token_id}, Probability = {top_probability:.4f}, Text = '{top_token}'")
                    #     top_token_model.append([top_token, top_probability])

                    generated_sequence = generation_output.sequences[0]
                    output = self.tokenizer.decode(generated_sequence).split("Response:\n\"")[-1]
                    next_token_id = generated_sequence[len(combined_input_ids) + 1]
                    model_next_token = self.tokenizer.decode(next_token_id)

                    next_char_id = movie[char_idx]
                    next_char = self.tokenizer.decode(next_char_id)
                    probability_of_A = softmax_probs[next_char_id].item()
                    logits_of_A = logits[next_char_id].item() 
                    

                    # '''
                    # # temp
                    # logits_of_A, probability_of_A = 1.0, 1.0



                    rt_logits_frame[movie_idx * 2 + idx][char_idx] = logits_of_A

                    rt_p_frame[movie_idx * 2 + idx][char_idx] = probability_of_A

                    # combined_input = self.tokenizer.decode(prefix_ids, return_tensors="pt")
                    # print(f'{movie_idx} model real output sequence is {model_next_token}, \
                    #       while we want {next_char} with prob {probability_of_A}, \
                    #       already given {combined_input}')
                        #    model real output = {output}, \


            now = datetime.now()
            formatted_time = now.strftime("%Y-%m-%d %H:%M:%S")
            print(f'movie index {movie_idx} done at {formatted_time}')
            if save_file:
                with open(output_logits_dir, 'w') as json_file:
                    json.dump(rt_logits_frame, json_file, indent=4)
                with open(output_pro_dir, 'w') as json_file:
                    json.dump(rt_p_frame, json_file, indent=4)

        return rt_p_frame, rt_logits_frame
    

    def score_seq_est_zero_fill(self, item_path, output_itemid_dir, start_idx, end_idx, run_idx, 
                        output_logits_dir, output_pro_dir, save_file = True,
                        top_p=1, top_k=4, num_beams=3,
                        num_return_sequences=3, max_new_tokens=40, stream_output=False,
                        temperature=1, do_sample=False, character_list=None, **kwargs):

        # decode and save titles 
        os.makedirs(os.path.dirname(output_itemid_dir), exist_ok=True)
        # if not os.path.exists(output_itemid_dir):
        if  os.path.exists(output_itemid_dir):
            if 'game' in item_path:
                items_save = []
                item_dict = self.get_games_list(item_path)
                id = 0
                for  movie,_ in item_dict.items():
                    # if movie != "Tom Clancy's The Division - Xbox One":
                    #     continue

                    (tokens_ids, tokens), (tokens_ids_, tokens_) = self.get_movie_tokens(movie, item_path)
                    if 'qwen' in output_itemid_dir:
                        items_save.append([id, [330] + tokens_ids + [1], tokens, tokens_ids_, tokens_, movie])
                    else:
                        items_save.append([id, [376] + tokens_ids + [29908, 2], tokens, tokens_ids_, tokens_, movie])
                    id += 1

            else:
                items_save = []
                item_dict = self.get_movies_list(item_path)
                i = 0
                for id, movie in item_dict.items():
                    # if movie != 'Seven (a.k.a. Se7en) (1995)':
                    #     continue
                    (tokens_ids, tokens), (tokens_ids_, tokens_) = self.get_movie_tokens(movie, item_path)
                    if 'qwen' in output_itemid_dir:
                        items_save.append([i, [330] + tokens_ids[:-1] + [9940, 151643], tokens, tokens_ids_, tokens_, movie])
                    else:
                        items_save.append([i, [376] + tokens_ids[:-1] + [5513, 2], tokens, tokens_ids_, tokens_, movie])

                    i += 1
        with open(output_itemid_dir, 'w') as json_file:
            json.dump(items_save, json_file, indent=4)
        with open(output_itemid_dir, 'r') as json_file:
            items_save = json.load(json_file)
        
        # inference
        inputs = self.tokenizer(self.zero_prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)       
        rt_logits_frame = []
        for _, movie_idx, tokens, movie_idx_, tokens_, movie in items_save:
            rt_logits_frame.append([.0 for id in movie_idx])
            rt_logits_frame.append([.0 for id in movie_idx_])  #不再加入第二种
        rt_p_frame = [i for i in rt_logits_frame]

    
        #
        now = datetime.now()
        formatted_time = now.strftime("%Y-%m-%d %H:%M:%S")
        print("Start inference at:", formatted_time)


        for movie_idx, (_, movie, tokens, movie_idx_, tokens_, title) in enumerate(items_save):
            if start_idx != -1 and end_idx != -1:
                if movie_idx < int(start_idx) or movie_idx > int(end_idx):
                    continue
            for idx, movieidx1 in enumerate([movie, movie_idx_]):
                if idx == 1:
                    continue
                
                for char_idx, char_id in enumerate(movieidx1):
                    '''
                    
                    prefix_ids =  torch.tensor(movie[:char_idx]).to(self.device)
                    combined_input_ids = torch.cat([input_ids[0], prefix_ids], dim=0)
                    combined_input_ids = input_ids if char_idx == 0 else combined_input_ids.unsqueeze(0)
                    generation_config = GenerationConfig(
                        temperature=self.temperature,
                        top_p=self.top_p,
                        top_k=self.top_k,
                        num_beams=self.num_beams,
                        num_return_sequences=self.num_beams,
                        **kwargs,
                    )

                    with torch.no_grad():
                        generation_output = self.model.generate(
                            input_ids=combined_input_ids,
                            generation_config=generation_config,
                            return_dict_in_generate=True,
                            output_scores=True,
                            max_new_tokens=self.max_new_tokens,
                            # use_cache=True,
                            # pad_token_id=self.tokenizer.eos_token_id
                        )

                    # get next token probablity
                    logits = generation_output.scores[0][0]  
                    softmax_probs = F.softmax(logits, dim=-1)
                    top_probs, top_indices = torch.topk(softmax_probs, k=self.top_k_token)
                    top_token_model = []

                    # see the top 5 choice
                    for i in range(5):
                        top_token_id = top_indices[i].item()  
                        top_token = self.tokenizer.decode([top_token_id]) 
                        top_probability = top_probs[i].item()  
                        print(f"Rank {i+1}: Token ID = {top_token_id}, Probability = {top_probability:.4f}, Text = '{top_token}'")
                        top_token_model.append([top_token, top_probability])

                    generated_sequence = generation_output.sequences[0]
                    output = self.tokenizer.decode(generated_sequence).split("Response:\n\"")[-1]
                    next_token_id = generated_sequence[len(combined_input_ids) + 1]
                    model_next_token = self.tokenizer.decode(next_token_id)

                    next_char_id = movie[char_idx]
                    next_char = self.tokenizer.decode(next_char_id)
                    probability_of_A = softmax_probs[next_char_id].item()
                    logits_of_A = logits[next_char_id].item() 
                    

                    # '''
                    # # temp
                    logits_of_A, probability_of_A = 1.0, 1.0



                    rt_logits_frame[movie_idx * 2 + idx][char_idx] = logits_of_A

                    rt_p_frame[movie_idx * 2 + idx][char_idx] = probability_of_A

                    # combined_input = self.tokenizer.decode(prefix_ids, return_tensors="pt")
                    # print(f'{movie_idx} model real output sequence is {model_next_token}, \
                    #       while we want {next_char} with prob {probability_of_A}, \
                    #       already given {combined_input}')
                        #    model real output = {output}, \


            now = datetime.now()
            formatted_time = now.strftime("%Y-%m-%d %H:%M:%S")
            print(f'movie index {movie_idx} done at {formatted_time}')
        if save_file:
            with open(output_logits_dir, 'w') as json_file:
                json.dump(rt_logits_frame, json_file, indent=4)
            with open(output_pro_dir, 'w') as json_file:
                json.dump(rt_p_frame, json_file, indent=4)

        return rt_p_frame, rt_logits_frame
    


    def score_token_cal_coe_est(self, train, movies_frame, movies_list):
        #根据seq计算的频率矩阵，计算每个token的频率矩阵
        #step1.计算每个token应该具有的概率
        version = 'v2'


        with open(f'./save_frame/movies_save_{version}.json', 'r') as json_file:
            movies_save = json.load(json_file)
        # 1. 统计所有 token 类型的数量
        unique_tokens = set([i for sublist in movies_save for i in sublist[0]])
        #刚改到这


        unique_tokens_dict = {}  # 使用集合来去重

        for idx, sublist in enumerate(unique_tokens):
            unique_tokens_dict[sublist] = idx  # 添加每个子列表中的 token 到集合中
        with open(f'./save_frame/unique_tokens_dict_{version}.json', 'w') as json_file:
            json.dump(unique_tokens_dict, json_file, indent=4)
        self.max_token_len = len(unique_tokens)
        print('max_token_len', self.max_token_len)
        # 2. 计算子列表的最大长度 M
        self.max_movie_len = max(len(sublist) for sublist,_ in movies_save) - 1
        self.len_movies = len(movies_save)
        # 3. 搭建一个存储的矩阵 
        #  row_dicts存储的是前缀，当movie长度为2时，row_dicts[2]不再存储她，因为没有下一个token了

        row_dicts = [] #注意第一个字典是不需要的
        # row_dicts[0] = []
        for char_idx in range(self.max_movie_len): 
            row_dict = {}
            prefix_idx = 0
            for idx, (movies_token_ids_list , tokens) in enumerate(movies_save):
                if len(movies_token_ids_list) > char_idx and str(movies_token_ids_list[:char_idx+1]) not in row_dict:
                    row_dict[str(movies_token_ids_list[:char_idx+1])] = prefix_idx
                    prefix_idx += 1
        
            row_dicts.append(row_dict) 
        self.row_dicts = row_dicts
        serializable_row_dicts = [{str(key): value for key, value in row_dict.items()} for row_dict in row_dicts]

        with open(f'./save_frame/row_dicts_{version}.json', 'w') as json_file:
            json.dump(serializable_row_dicts, json_file, indent=4)


        #根据row_dicts来创建
        
        lengths_list = [len(row_dict) for row_dict in row_dicts]
        # cal_results = [csr_matrix((lengths_list[i], self.max_token_len)) for i in range(self.max_movie_len)]


        # # 填充数组
        # total_num = 0
        # for i in range(self.max_movie_len):
        #     cal_results[i] = np.zeros((lengths_list[i], self.max_token_len))
        #     total_num += lengths_list[i] * self.max_token_len
        # print(total_num)
        cal_results = [lil_matrix((lengths_list[i], self.max_token_len)) for i in range(self.max_movie_len)]

        # 4.将我的token全部放入这个矩阵当中
        for char_idx in range(self.max_movie_len): 
            row_dict = {}
            for idx, (movies_token_ids_list, tokens) in enumerate(movies_save):
                if len(movies_token_ids_list) > char_idx + 1:
                    token = movies_token_ids_list[char_idx + 1]
                    row_idx = row_dicts[char_idx][str(movies_token_ids_list[:char_idx + 1])]
                    cal_results[char_idx][row_idx, unique_tokens_dict[token]] += 1
        cal_results = [i.tocsr() for i in cal_results]
        print('done for cal_results')
        # 5. 归一化处理 目前是先除以当前所有token的概率

        for idx, cal_result in enumerate(cal_results):
            data = []
            rows, cols = cal_result.nonzero()
            for i in range(len(rows)):
                row_sum = cal_result[rows[i], :].sum()
                if row_sum > 0:
                    data.append(cal_result[rows[i], cols[i]] / row_sum)
                else:
                    data.append(0)
            # 用归一化后的数据更新稀疏矩阵
            cal_results[idx] = csr_matrix((data, (rows, cols)), shape=(lengths_list[idx], self.max_token_len))


        #step2.提取模型对每个模型的概率估计,这里我倾向于做省略，我只会增加前缀是不为空的前缀，否则就会出现 M * N 个前缀

        with open(f'./save_frame/rt_p_frame_all_{version}.json', 'r') as json_file:
            rt_p_frame_all = json.load(json_file)



        # 创建反向查找字典
        reversed_row_dicts = [{v: k for k, v in row_dict.items()} for row_dict in row_dicts]


        # 使用lil_matrix暂存，然后再转换为csr_matrix
        temp_cal_model_pro = [lil_matrix((lengths_list[i], self.max_token_len)) for i in range(self.max_movie_len)]
        

        # 4.将我的token全部放入这个矩阵当中
        #warning,这一步存的tokenid放的位置可能是错了
        for char_idx in range(self.max_movie_len): 
            row_dict = {}
            for idx, movie_ps in enumerate(rt_p_frame_all):
                movies_token_ids_list = movies_save[idx][0]
                if len(movie_ps) >= char_idx + 1: #movie_ps比movies_save短一个，少一个1
                    
                    p = movie_ps[char_idx]
                    token = movies_save[idx][0][char_idx + 1]
                    row_idx = row_dicts[char_idx][str(movies_token_ids_list[:char_idx + 1])]
                    temp_cal_model_pro[char_idx][row_idx, unique_tokens_dict[token]] = p

            # cal_model_pro_csr = [i.tocsr() for i in temp_cal_model_pro]

                # 转换为csr格式以提高存储效率
            cal_model_pro_csr = temp_cal_model_pro[char_idx].tocsr()
        
            # 将当前char_idx的矩阵逐步保存为单独的文件
            sp.save_npz(f'./save_frame/cal_model_pro_{version}/cal_model_pro_{char_idx}.npz', cal_model_pro_csr)
            # sp.save_npz(f'./save_frame/temp_cal_model_pro_{version}/temp_cal_model_pro_{char_idx}.npz', cal_model_pro_csr)

            #step3.直接提取校准系数


            cal_model_pro_adj = [[b / a if a!= 0 else 0 for a, b in zip(row_A, row_B)] for row_A, row_B in zip(temp_cal_model_pro[char_idx].toarray(), cal_results[char_idx].toarray())]
            sp.save_npz(f'./save_frame/cal_model_pro_adj_{version}/cal_model_pro_adj_{char_idx}.npz', cal_model_pro_csr)
            print(f'end for {char_idx}')
        print('')

    def est_seq_adj(self, item_path, training_path, output_itemid_dir, 
                        output_logits_dir, output_pro_dir,):

        with open(output_itemid_dir, 'r') as json_file:
            items_save = json.load(json_file)  

        items_save_ = []
        for id, tokens_ids, tokens, tokens_ids_, tokens_, movie in items_save:
            items_save_.append([id, tokens_ids, tokens, movie])
            items_save_.append([id, tokens_ids_, tokens_, movie])
        items_save = items_save_


        # train distribution
        if os.path.exists(os.path.join(os.path.dirname(output_itemid_dir), 'movie_count.json')):
            df = pd.read_csv(training_path)
            print('load ')
            df['history_movie_id'] = df['history_movie_id'].apply(eval)
            movie_id_list = [movie_id for sublist in df['history_movie_id'] for movie_id in sublist]
            movie_count = Counter(movie_id_list)
            movie_len = sum([v for k, v in movie_count.items()])
            movie_count = {id:float(movie_count[str(id)]) / float(movie_len) for id, _, _, title in items_save}
            with open(os.path.join(os.path.dirname(output_itemid_dir), 'movie_count.json'), 'w') as json_file:
                json.dump(movie_count, json_file, indent=4)

        with open(os.path.join(os.path.dirname(output_itemid_dir), 'movie_count.json'), 'r') as json_file:
            movie_count = json.load(json_file)  
        # load and adj
        with open(os.path.join(os.path.dirname(output_itemid_dir), 'logits_all.json'), 'r') as json_file:
            rt_logits_frame = json.load(json_file) 
        with open(os.path.join(os.path.dirname(output_itemid_dir), 'probability_all.json'), 'r') as json_file:
            rt_p_frame = json.load(json_file)  

        print(len(rt_p_frame), len(movie_count))

        # movie_p_list = [functools.reduce(lambda x, y: x + y, movie) / len(movie) for movie in rt_p_frame]
        # movie_logits_list = [functools.reduce(lambda x, y: x + y, movie) / len(movie) for movie in rt_logits_frame]
        #第一种算法
        movie_p_list = [functools.reduce(lambda x, y: x + math.log(y), movie) / len(movie) for movie in rt_p_frame
                            ]
        # movie_count:key为item的id，movie_p_list：idx为items_save的顺序
        movie_p_adj = np.array([movie_count[itemid] / movie_p_list[idx] for idx, (itemid, _, _, title) in enumerate(items_save)])
        #第二种算法
        movie_p_list = []
        for movie in rt_p_frame:
            if sum(movie) == 0:
                continue
            len_cal = []
            temp = []
            for idx, p in enumerate(movie):
                if p < 0.5:
                    temp.append(p * (1.0 - 0 * idx))
                    len_cal.append(1.0 - 0 * idx)
            movie_p_list.append(sum(temp) / sum(len_cal))
                
        # movie_p_list = [i / sum(movie_p_list) for i in movie_p_list]
        
        
        # movie_logits_adj = [movie_count[itemid] / movie_logits_list[idx] for idx, (itemid, _, _, title) in enumerate(items_save)]
        # movie_p_adj = (movie_p_adj - np.min(movie_p_adj)) / (np.max(movie_p_adj) - np.min(movie_p_adj))

        # draw_moti2(movie_count, items_save, movie_p_list)


        with open(os.path.join(os.path.dirname(output_itemid_dir),'./movie_p_adj.json'), 'w') as json_file:
            json.dump(movie_p_list, json_file, indent=4)
        
        # with open(os.path.join(os.path.dirname(output_itemid_dir), './movie_logist_adj.json'), 'w') as json_file:
        #     json.dump(movie_logits_adj, json_file, indent=4)


    def build_hash_dict(self, base_model, items_save):

        prefixID = []
        prefixID = [movie_id_list for id, movie_id_list, _, title in items_save] #没有add \“进去，可能会跟实际有偏差
        hash_dict = defaultdict(dict)
        sasrec_dict = defaultdict(dict)
        for index, ID in enumerate(prefixID):
            # ID.append(self.tokenizer.eos_token_id)
            for i in range(len(ID)):
                hash_number = self.get_hash(ID[:i])
                hash_dict[hash_number][ID[i]] = .0
                sasrec_dict[hash_number][ID[i]] = .0
        self.hash_dict = hash_dict
        return hash_dict



    def get_hash(self, x):
        x = [str(_) for _ in x]
        return '-'.join(x)


    def get_train_dis(self, training_path):
        df = pd.read_csv(training_path)
        if 'game' in training_path:
            df['history_item_id'] = df['history_item_id'].apply(eval)
            movie_id_list = [movie_id for sublist in df['history_item_id'] for movie_id in sublist]
        else:
            df['history_movie_id'] = df['history_movie_id'].apply(eval)
            movie_id_list = [movie_id for sublist in df['history_movie_id'] for movie_id in sublist]
        movie_count = Counter(movie_id_list)
        return movie_count

    def est_token_adj(self, item_path, training_path, output_itemid_dir, 
                        output_logits_dir, output_pro_dir,):
        '''fill in token adj accoding to seq adj'''
        working_dir = os.path.dirname(output_itemid_dir)
        with open(output_itemid_dir, 'r') as json_file:
            items_save = json.load(json_file)  


        # trainsform items_save ([movie1,movie1_], [movie2,movie2_]) into [movie1],[movie1_], [movie2],[movie2_]
        # id, tokens_ids, tokens, tokens_ids_, tokens_, movie
        items_save_ = []
        for id, tokens_ids, tokens, tokens_ids_, tokens_, movie in items_save:
            items_save_.append([id, tokens_ids, tokens, movie])
            items_save_.append([id, tokens_ids_, tokens_, movie]) ##不再加入第二种
        items_save = items_save_
        
        with open(os.path.join(working_dir,'./probability_all.json'), 'r') as json_file:
            movie_p_adj = json.load(json_file)  
        with open(os.path.join(working_dir,'./logits_all.json'), 'r') as json_file:
            movie_logits_adj = json.load(json_file) 

        # add 376 to the first position 这里好奇怪
        items_save = [[id,  movie_id_list, _, title] for id, movie_id_list, _, title in items_save]
        movie_p_adj = [ p  for p in movie_p_adj ]
        movie_logits_adj = [ p for p in movie_logits_adj]

        # if 'movie' in item_path:

        #     items_save = [[id, [376] + movie_id_list, _, title] for id, movie_id_list, _, title in items_save]
        # elif 'game' in item_path:
        #     items_save = [[id, [376] + movie_id_list, _, title] for id, movie_id_list, _, title in items_save]

        # movie_p_adj = [[1.0] + p + [1.0] for p in movie_p_adj ]
        # movie_logits_adj = [[1.0] + p +[1.0] for p in movie_logits_adj]

        # compute set frequency
        train_dict = self.build_hash_dict('', items_save)
        p_dict = copy.deepcopy(train_dict)
        logits_dict = copy.deepcopy(train_dict)


        train_movie_count = self.get_train_dis(training_path)



        for movie_idx, (id, movie_id_list, _, title) in enumerate(items_save):
            # movie_id_list.append(self.tokenizer.eos_token_id)
            for idx, movie_id in enumerate(movie_id_list):
                train_dict[self.get_hash(movie_id_list[:idx])][movie_id] += train_movie_count[id] #这里不对
                p_dict[self.get_hash(movie_id_list[:idx])][movie_id] += movie_p_adj[movie_idx][idx]
                logits_dict[self.get_hash(movie_id_list[:idx])][movie_id] += movie_logits_adj[movie_idx][idx]
        
        for prefix, pro_tokens_dict in train_dict.items():
            for token, p in pro_tokens_dict.items():
                train_dict[prefix][token] = float(p) / float(sum(train_dict[prefix].values())) if sum(train_dict[prefix].values()) else 0
        for prefix, pro_tokens_dict in p_dict.items():
            for token, p in pro_tokens_dict.items():
                p_dict[prefix][token] = float(p) / float(sum(p_dict[prefix].values())) if sum(p_dict[prefix].values()) else 0
        # with open(os.path.join(working_dir,'./token_adj_p.json'), 'w') as json_file:
        #     json.dump(train_dict, json_file, indent=4)
        # compute seq cal frequency
        adj_logits_dict = copy.deepcopy(train_dict)
        adj_p_dict = copy.deepcopy(train_dict)
        for prefix, pro_tokens_dict in train_dict.items():
            for token, p in pro_tokens_dict.items():
                # adj_logits_dict[prefix][token] = train_dict[prefix][token] / logits_dict[prefix][token] if logits_dict[prefix][token] else 0
                # adj_p_dict[prefix][token] = train_dict[prefix][token] / p_dict[prefix][token]
                if not p_dict[prefix][token]:
                    adj_p_dict[prefix][token] = math.log(train_dict[prefix][token]) if train_dict[prefix][token] else .0
                    continue
                adj_p_dict[prefix][token] = math.log(train_dict[prefix][token]) - math.log(p_dict[prefix][token]) if train_dict[prefix][token] else .0


        # regulization
        for prefix, pro_tokens_dict in adj_p_dict.items():
            for token, p in pro_tokens_dict.items():
                adj_p_dict[prefix][token] = adj_p_dict[prefix][token]/ sum(pro_tokens_dict.values()) if sum(pro_tokens_dict.values()) else 0

        # 将不符合dict2.json的数据全部maDELETE_ME掉


        with open('dis2.json', 'r') as json_file:
            dis = json.load( json_file)
        selected = set(i[2]-1 for i in dis[:50] + dis[-50:])
        for idx, (id, tokens_ids_, tokens_, movie) in enumerate(items_save):
            if idx not in selected:
                prefix_ids = tokens_ids_
                for prefix_id, prefix in enumerate(prefix_ids):
                    if prefix_id != len(prefix_ids) - 1:
                        adj_p_dict[self.get_hash(prefix_ids[:prefix_id + 1])][prefix_ids[prefix_id + 1]] = .0



        with open(os.path.join(working_dir,'./token_adj_logits.json'), 'w') as json_file:
            json.dump(adj_logits_dict, json_file, indent=4)
        
        with open(os.path.join(working_dir, './token_adj_p.json'), 'w') as json_file:
            json.dump(adj_p_dict, json_file, indent=4)




            
    def fill_in_score_seq_est_selected(self, item_path, output_itemid_dir, 
                        start_idx, end_idx, run_idx,
                        output_logits_dir, output_pro_dir,):

        # load all file
        working_dir = os.path.dirname(output_itemid_dir)
        with open(output_itemid_dir, 'r') as json_file:
            items_save = json.load(json_file)     
        with open(output_pro_dir, 'r') as json_file:
            rt_p_frame = json.load(json_file)             

        with open(working_dir + '/dis.json', 'r') as json_file:
            dis = json.load(json_file)
        topk = int(len(dis) * 0.05)
        selected = set(i[0] for i in dis[:topk] + dis[-topk:])
        zero_id_p_list = []
        for idx, sublist in enumerate(rt_p_frame):
            if idx == 0:
                if not all(x != 0 for x in sublist) and items_save[idx][-1] in selected:
                    zero_id_p_list.append(idx)
            else:

                if idx % 2 == 0 and not all(x != 0 for x in sublist) and items_save[idx // 2][-1] in selected:
                    zero_id_p_list.append(idx)


        for idx in zero_id_p_list:
            if idx % 2 == 1:
                continue
            temp_rt_p_frame, temp_rt_logits_frame = self.score_seq_est(item_path, 
                                                                    output_itemid_dir, idx, idx, run_idx,
                                                                    output_logits_dir, output_pro_dir, save_file = False)

            rt_p_frame[idx] = temp_rt_p_frame[idx]

        zero_id_logits_list = [idx for idx, sublist in enumerate(rt_p_frame) if not all(x != 0 for x in sublist) and items_save[idx] in selected]
        
        # save to all.file
        if len(zero_id_logits_list) == 0:
            # with open(output_logits_dir, 'w') as json_file:
            #     json.dump(rt_logits_frame, json_file, indent=4)
            with open(output_pro_dir, 'w') as json_file:
                json.dump(rt_p_frame, json_file, indent=4)





    def fill_in_score_seq_est_single(self, item_path, output_itemid_dir, 
                        start_idx, end_idx, run_idx,
                        output_logits_dir, output_pro_dir,):

        # load all file
        with open(output_itemid_dir, 'r') as json_file:
            items_save = json.load(json_file)     
        rt_logits_frame = []
        for _, movie_idx, tokens, movie_idx_, tokens_, movie in items_save:
            rt_logits_frame.append([.0 for id in movie_idx])
            rt_logits_frame.append([.0 for id in movie_idx_])
        rt_p_frame = [i for i in rt_logits_frame]
        folder_path = os.path.dirname(output_itemid_dir)
        working_dir = os.path.dirname(output_itemid_dir)
        with open(working_dir + '/dis.json', 'r') as json_file:
            dis = json.load(json_file)
        topk = int(len(dis) * 0.05)
        selected = set(i[0] for i in dis[:topk] + dis[-topk:])

        def fill_in_single_file(file_fill, fill_dict):

            for movie_idx, (_, movie, tokens, movie_idx_, tokens_, title) in enumerate(items_save):
                if title not in selected:
                    continue

            with open(folder_path + '/' + file_fill, 'r') as json_file:
                temp_rt_logits_frame = json.load(json_file)   

            
            for idx, movie_num in enumerate(temp_rt_logits_frame):
    
                if all(x != 0 for x in movie_num):
                    fill_dict[idx] = movie_num

            return fill_dict



        for file in os.listdir(folder_path):
            if file.startswith('item_id') or 'all' in file:
                continue
            if file.startswith('logits') :
                rt_logits_frame = fill_in_single_file(file, rt_logits_frame)
            elif file.startswith('probability'):
                rt_p_frame = fill_in_single_file(file, rt_p_frame)   


        # merge previous dicts
        with open('./item_distribution/0_1024_50_bak/probability_all.json', 'r') as json_file:
            rt_p_frame_pre = json.load(json_file)  
        with open('./item_distribution/0_1024_50_bak/logits_all.json', 'r') as json_file:
            rt_logits_frame_pre = json.load(json_file) 
        for idx, _ in enumerate(rt_logits_frame_pre):
            rt_logits_frame[idx * 2 + 1] = rt_logits_frame_pre[idx]
            rt_p_frame[idx * 2 + 1] = rt_p_frame_pre[idx]

        zero_id_p_list = [idx for idx, sublist in enumerate(rt_p_frame) if not all(x != 0 for x in sublist)]
        print(f'length of zero_id_list: {len(zero_id_p_list)}')
        print(len(items_save))
        # print(zero_id_p_list, zero_id_logits_list)




        for idx in zero_id_p_list:
            if idx % 2 == 1:
                continue
            temp_rt_p_frame, temp_rt_logits_frame = self.score_seq_est(item_path, 
                                                                    output_itemid_dir, idx, idx, run_idx,
                                                                    output_logits_dir, output_pro_dir, save_file = False)

            rt_p_frame[idx] = temp_rt_p_frame[idx]
            rt_logits_frame[idx] = temp_rt_logits_frame[idx]
        zero_id_logits_list = [idx for idx, sublist in enumerate(rt_p_frame) if not all(x != 0 for x in sublist)]
        
        # save to all.file
        if len(zero_id_logits_list) == 0:
            # with open(output_logits_dir, 'w') as json_file:
            #     json.dump(rt_logits_frame, json_file, indent=4)
            with open(output_pro_dir, 'w') as json_file:
                json.dump(rt_p_frame, json_file, indent=4)

def main(
    base_model: str = "",
    lora_weights: str = "",
    item_path: str = "",
    item_distribution: str = "",
    start_idx: int=-1,
    end_idx: int=-1,
    output_itemid_dir: str = "",
    output_logits_dir: str = "",
    output_pro_dir: str = "",
    run_idx: int=1,
    training_path: str = "./data/movie/train.csv",
    constrain_only: bool = True,
):
    model = LLM_item_est(base_model, lora_weights, item_path,)
    

    model.score_seq_est(item_path, output_itemid_dir, 
                        start_idx, end_idx, run_idx,
                        output_logits_dir, output_pro_dir,)
    # model.score_seq_est_zero_fill(item_path, output_itemid_dir, 
    #                     start_idx, end_idx, run_idx,
    #                     output_logits_dir, output_pro_dir,)


    # model.fill_in_score_seq_est_selected(item_path, output_itemid_dir, 
    #                     start_idx, end_idx, run_idx,
    #                     output_logits_dir, output_pro_dir,)
    
    # model.est_seq_adj(item_path, training_path, output_itemid_dir, 
    #                     output_logits_dir, output_pro_dir,)
  
    model.est_token_adj(item_path, training_path, output_itemid_dir, 
                        output_logits_dir, output_pro_dir,)



if __name__ == '__main__':
    fire.Fire(main)