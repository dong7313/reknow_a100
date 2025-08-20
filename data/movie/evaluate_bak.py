from transformers import GenerationConfig, LlamaForCausalLM, LlamaTokenizer
import transformers
import torch
import os
import sys
import math
import json
import fire
import time
import functools
import torch.nn.functional as F
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import difflib
from metric.metric import *





if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
import Levenshtein
try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass

import argparse



def get_match_seq(real_id, seq_match):
    return seq_match['_'.join(map(str, real_id))] 

def get_closest_match(predict, movie_names, threshold=0.6, n=1):
    distances = [(name, Levenshtein.ratio(predict, name)) for name in movie_names]
    distances = sorted(distances, key=lambda x: x[1], reverse=True)
    
    # 过滤掉相似度低于阈值的匹配
    matches = [name for name, score in distances if score >= threshold]
    return matches[:n]  # 返回前 n 个最匹配的项

def get_distri(test_data,  movie_new_id_dict, output_itemid_dir):
    #找到output的分布和predict的分布差距比较大的几个item
    predict_dis = defaultdict(int)
    test_dis = defaultdict(int)
    seq_match = {}

    with open(output_itemid_dir, 'r') as json_file:
        items_save = json.load(json_file)  
    items_save_ = []
    for id, tokens_ids, tokens, tokens_ids_, tokens_, movie in items_save:
        items_save_.append([id, tokens_ids, tokens, movie])
        items_save_.append([id, tokens_ids_, tokens_, movie])
    items_save = items_save_
    for idx, (id, tokens_ids, tokens, movie) in enumerate(items_save):
        seq_match['_'.join(map(str, [376] + tokens_ids))] = [idx, movie]
    wrong = 0
    
    for i in range(len(test_data)):
    

        target_movie = test_data[i]['output'].strip("\"")
        target_movie_id = movie_new_id_dict[target_movie]
        
        for rec in [test_data[i]['real_ids'][0]]:
            try:
                rec = get_match_seq(rec, seq_match)
                predict_dis[items_save[rec[0]][-1]] += 1
            except:
                wrong += 1
                pass
        # print(target_movie_id, rec[0])
        test_dis[items_save[target_movie_id*2][-1]] += 1

    movies_id_ = {}
    for idx, (id, tokens_ids, tokens, movie) in enumerate(items_save):
        movies_id_[movie] = idx
    dis = []
    for id, fre in test_dis.items():
        dis.append([id, predict_dis[id] - fre, movies_id_[id]])
    dis = sorted(dis, key = lambda x:x[1])
    with open('dis.json', 'w') as json_file:
        json.dump(dis, json_file, indent=4)

       
    print('')



def get_unsatis_results(test_data, movie_dict, cal_movies_score, output_itemid_dir, tokenizer, movie_new_id_dict):
    movie_names = list(movie_dict.keys())
    with open(output_itemid_dir, 'r') as json_file:
        items_save = json.load(json_file)  
    items_save_ = []
    for id, tokens_ids, tokens, tokens_ids_, tokens_, movie in items_save:
        items_save_.append([id, tokens_ids, tokens, movie])
        items_save_.append([id, tokens_ids_, tokens_, movie])
    items_save = items_save_


    with open(os.path.join(os.path.dirname(output_itemid_dir),'./movie_p_adj.json'), 'r') as json_file:
        movie_p_adj = json.load(json_file)
    with open(os.path.join(os.path.dirname(output_itemid_dir), 'movie_count.json'), 'r') as json_file:
        movie_count = json.load(json_file)  
    # load and adj
    with open(os.path.join(os.path.dirname(output_itemid_dir), 'logits_all.json'), 'r') as json_file:
        rt_logits_frame = json.load(json_file) 
    with open(os.path.join(os.path.dirname(output_itemid_dir), 'probability_all.json'), 'r') as json_file:
        rt_p_frame = json.load(json_file) 
    movie_p_list = [] 

    for movie in rt_p_frame:
        len_cal = []
        temp = []
        for idx, p in enumerate(movie):
            if p < 0.5:
                temp.append(math.log(p) * (1.0 - 0.2 * idx))
                len_cal.append(1.0 - 0.2 * idx)
        movie_p_list.append(sum(temp) / sum(temp))
                
    # movie_p_list = [functools.reduce(lambda x, y: x + math.log(y), movie) / len(movie) for movie in rt_p_frame
    #                     ]
    
    # movie_count:key为item的id，movie_p_list：idx为items_save的顺序
    with open('dis.json', 'r') as json_file:
        dis = json.load( json_file)
    selected = set(i[2]-1 for i in dis[:25] + dis[-25:])
    movie_p_adj = [math.log(movie_count[itemid]) - movie_p_list[idx] if movie_count[itemid] and idx in selected else 0 for idx, (itemid, _, _, title) in enumerate(items_save)  ]



    
    seq_match = {}
    for idx, (id, tokens_ids, tokens, movie) in enumerate(items_save):
        seq_match['_'.join(map(str, [376] + tokens_ids))] = [idx, movie]


    def get_match_seq(real_id):

        return seq_match['_'.join(map(str, real_id))] 
        

    # test_data = [test_data[i] for i in [1477, 2264,2743, 3763,4438]]
    # test_data = [test_data[1477]]
    # for i, data in enumerate(test_data):
    for i, data in enumerate(tqdm(test_data)):
        cals = []
        real_cals = []
        true_index = -1
        for idx, predict in enumerate(test_data[i]['real_ids']):
            if test_data[i]['output'] in test_data[i]['predict'][idx]:
                true_index = idx
            try:
                match_movie = get_match_seq(predict)
                movie = test_data[i]['predict'][idx]
                score = test_data[i]['real_score'][idx]
                # closest_match = get_closest_match(movie, movie_names)
                # item_id = movie_dict[closest_match[0]] #movie_id是在movie_p_adj中的位置
                item_id = movie_new_id_dict[match_movie[1]]
                # print(match_movie[1], movie, item_id,)
                cal = movie_p_adj[item_id * 2]

                # item_id = movie_new_id_dict[match_movie[0]]
                # # print(match_movie[1], movie, item_id,)
                # cal = movie_p_adj[item_id ]

        
                cals.append(cal)
            except:
                cal = 0
            real_cals.append(test_data[i]['real_score'][idx] + cal * 0.1)
        if true_index != -1:
            print(test_data[i]['real_score'], cals, real_cals, test_data[i]['predict'], test_data[i]['output'],true_index)
        sorted_output = sorted(list(zip(real_cals, test_data[i]['predict'])), key=lambda x: x[0], reverse=True)
        real_predict = [x[1] for x in sorted_output]
        test_data[i]['cals'] = cals
        test_data[i]['real_cals'] = real_cals
        test_data[i]['predict_pre'] = test_data[i]['predict']
        test_data[i]['predict'] = real_predict
        
        

    
    
    # # 找一下最top容易歪曲的item
    # mistaken = defaultdict(int)
    # for i, data in enumerate(tqdm(test_data)):
    #     for out in test_data[i]['predict'][1:]:
    #         if test_data[i]['output'] in out and  'Lord of the Rings: The Two Towers, The (2002)' in test_data[i]['output']:
    #             mistaken[out] += 1
    #             print(test_data[i]['output'])
    #             print(i)
    print('')
    return test_data
def get_seq_cal(test_data, movie_dict, cal_movies_scores, W, M, cutoff = 4, cal_scale = 1.0, cal_base = False):

    avg = sum(cal_movies_scores.values()) / len(cal_movies_scores)
    
    movie_names = list(movie_dict.keys())
    for i, data in enumerate(tqdm(test_data, desc="Processing test data", ncols=100, leave=False, dynamic_ncols=True)):
        real_predict = []
        scores = []
        cal_scores = []
        
        predicts = test_data[i]['predict']
        real_ids = test_data[i]['real_ids']
        real_logits = test_data[i]['real_logits']
        real_ps = test_data[i]['real_ps']
        log_ps = [[math.log(p) for p in ps] for ps in real_ps]
        if cal_base:
            test_data[i]['predict'] = predicts[:4]
            continue
        upper_bound = np.percentile(list(cal_movies_scores.values()), W)
        lower_bound = np.percentile(list(cal_movies_scores.values()), M)

        for idx, predict in enumerate(predicts):
            # Find closest match in movie library
            # closest_match = difflib.get_close_matches(predict, movie_names, n=1)
            closest_match = get_closest_match(predict, movie_names)

            mat_score = .0
            if closest_match:
                mat_score = Levenshtein.ratio(predict, closest_match[0])

                # mat_score = difflib.SequenceMatcher(None, predict, closest_match[0]).ratio()
            if mat_score >= 0.6:
                item_id = movie_dict[closest_match[0]]
                cal_scores.append(cal_movies_scores[item_id])
                scores.append(sum(math.log(p) for p in real_ps[idx]) * (min(lower_bound, max(cal_movies_scores[item_id], upper_bound))  ** cal_scale))
            else:
                cal_scores.append(0)
                scores.append(sum(math.log(p) for p in real_ps[idx]) * avg)
        sorted_output = sorted(list(zip(scores, predicts)), key=lambda x: x[0], reverse=True)
        real_predict = [x[1] for x in sorted_output]
        # test_data[i]['predict_pre'] = predicts
        # test_data[i]['predict'] = real_predict[:cutoff]      


    return test_data



def main(
    input_dir: str = '',
    current_dir: str = './data/movie/',
    train_dir: str = './data/movie/train.csv', 
    item_path: str = './data/movie/movies.dat',
    inference_type: str = 'seq_load',
    output_itemid_dir: str = './item_distribution/0_1024_50/item_id.json',
    cal_scale: float = 1.0,
    W: int = 80,
    M: int = 10
):


    path = [input_dir]
    base_model = "meta-llama/Llama-2-7b-DELETE_ME"
    tokenizer = LlamaTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
    model = LlamaForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.to(device) 
    model.config.pad_token_id = tokenizer.pad_token_id = 0  # unk
    model.config.bos_token_id = 1
    model.config.eos_token_id = 2
    model.eval()
    
    def batch(list1, batch_size=1):
        chunk_size = (len(list1) - 1) // batch_size + 1
        for i in range(chunk_size):
            yield list1[batch_size * i: batch_size * (i + 1)] 




    f = open(current_dir + './movies.dat', 'r', encoding='ISO-8859-1')
    movies = f.readlines()
    movie_names = [_.split('::')[1].strip("\"") for _ in movies]
    movie_ids = [int(_.split('::')[0].strip("\"")) for _ in movies]
    movie_dict = dict(zip(movie_names, movie_ids))
    movie_new_id_dict = {movie:i for i, movie in enumerate(movie_names)}
    result_dict = dict()
    def create_movie_embedding():
        item_embedding = []
        for i, batch_input in tqdm(enumerate(batch(movie_names, 16))):
            input = tokenizer(batch_input, return_tensors="pt", padding=True).to(device)
            input_ids = input.input_ids.to(device)
            attention_maDELETE_ME = input.attention_maDELETE_ME.to(device)
            outputs = model(input_ids, attention_maDELETE_ME=attention_maDELETE_ME, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            item_embedding.append(hidden_states[-1][:, -1, :].detach().cpu())
            # break
        item_embedding = torch.cat(item_embedding, dim=0)
        torch.save(item_embedding, current_dir + 'movie_embedding.pt')
        print(item_embedding.shape, len(movie_names))

    if not os.path.exists(current_dir + "./movie_embedding.pt"):
        create_movie_embedding()


    for p in path:
        result_dict[p] = {
            "NDCG": [],
            "HR": [],
        }
        # if inference_type == 'base':
        f = open(p, 'r')
        test_data = json.load(f)
        f.close()
        # test_data = test_data[:544] #1355
        # test_data = test_data[3741:4393]
        test_data_ = []
        for i in test_data:
            if 'predict' in i:
                test_data_.append(i)
        test_data = test_data_
        print(len(test_data
                  ))
        
        # test_data = [test_data[i] for i in [3747, 4394, 2716, 2196 , 1471]]
        
        if inference_type == 'seq_cal':
            cal_movies_scores = []
            with open(output_itemid_dir, 'r') as json_file:
                items_save = json.load(json_file)  
            items_save_ = []
            for id, tokens_ids, tokens, tokens_ids_, tokens_, movie in items_save:
                items_save_.append([id, tokens_ids, tokens, movie])
                items_save_.append([id, tokens_ids_, tokens_, movie])
            items_save = items_save_
            with open(os.path.join(os.path.dirname(output_itemid_dir),'movie_p_adj.json'), 'r') as json_file:
                movie_p_adj = json.load(json_file)
            cal_movies_scores = {int(id): movie_p_adj[idx] for idx, (id, _, _, title) in enumerate(items_save)}
            
            
            test_data = get_unsatis_results(test_data, movie_new_id_dict, cal_movies_scores, output_itemid_dir, tokenizer, movie_new_id_dict)
            # test_data = get_seq_cal(
            #     test_data = test_data, movie_dict = movie_dict, 
            #     # cal_movies_scores = cal_movies_scores, W = W, cutoff = 4, cal_scale = cal_scale, cal_base = True)
            #     cal_movies_scores = cal_movies_scores, W = W, M = M, cutoff = 4, cal_scale = cal_scale, )

                
            # with open(p.replace('.json', f'_{cal_scale}_cal.json'), 'w') as json_file:
            #     json.dump(test_data, json_file, indent=4)
            # get_distri(test_data,  movie_new_id_dict, output_itemid_dir) 
        elif inference_type == 'seq_load':
            with open(p.replace('.json', f'_{cal_scale}_cal.json'), 'r') as json_file:
                test_data = json.load(json_file)
        
        text = [_["predict"][0].strip(" ").strip("\"") for _ in test_data]
        output = [_["output"].strip("\"") for _ in test_data]


        
        movie_embedding = []
        def get_embeddings(texts):
            predict_embeddings_ = []

            for i, batch_input in tqdm(enumerate(batch(texts, 16))):
                input = tokenizer(batch_input, return_tensors="pt", padding=True).to(device)
                input_ids = input.input_ids
                attention_maDELETE_ME = input.attention_maDELETE_ME
                outputs = model(input_ids, attention_maDELETE_ME=attention_maDELETE_ME, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                predict_embeddings_.append(hidden_states[-1][:, -1, :].detach().cpu())
            return predict_embeddings_
        
        predict_embeddings = torch.cat(get_embeddings(text), dim=0).cuda() # N, D
        movie_embedding = torch.load(current_dir + "./movie_embedding.pt").cuda() # M, D
        dist = torch.cdist(predict_embeddings, movie_embedding, p=2)

            
        # '''检测一下丢token的问题，现在还是丢token'''

        # #
        # item_file = './item_distribution/0_1024_50/item_id.json'
        
        # my_token = set()
        # with open(item_file, 'r') as f:
        #     results = json.load(f)
        # for item in results:
        #     # print(item)
        #     for idx, id in enumerate(item[1]):
        #         my_token.add('_'.join(map(str, item[1][:idx])))
        #     for idx, id in enumerate(item[3]):
        #         my_token.add('_'.join(map(str, item[3][:idx])))

        # output_token = set()
        # rank = dist
        # rank = rank.argsort(dim = -1).argsort(dim = -1) # up return position #（N, M)
        # topk_list = [1, 3, 5, 10, 20, 50]
        # miss_sample = []
        # miss_sample_ids = []
        # for i in range(len(test_data)):
        #     target_movie = test_data[i]['output'].strip("\"")
        #     target_movie_id = movie_new_id_dict[target_movie]
        #     rankId = rank[i][target_movie_id].item()
        #     if rankId < 50:
        #         for idx, _ in enumerate(test_data[i]['real_ids'][0]):
        #             if _ == 0:
        #                 continue
        #             token_str = '_'.join(map(str, test_data[i]['real_ids'][0][1:idx]))
        #             if token_str not in my_token:
        #                 output_token.add(token_str)
        #                 miss_sample.append(test_data[i])
        #                 miss_sample_ids.append(i)
        # print(len(miss_sample))

    
        
        # print(len(my_token))
        # drop_tokens = output_token - my_token
        # drop_tokens_dup = set()
        # # for i in drop_tokens:
        # #     if '_'.join(i.split('_')[:-1]) in drop_tokens:
        # #         drop_tokens_dup.add
        # print(len(drop_tokens))


        rank = dist
        rank = rank.argsort(dim = -1).argsort(dim = -1) # up return position #（N, M)
        topk_list = [1, 3, 5, 10, 20, 50]
        print('start eval', time.ctime(time.time()))
               
        evaluation = Evaluation(rank, p, train_dir, item_path,)
        
        
        if inference_type.startswith('seqjjj'):
            text_pre = [_["predict_pre"][0].strip(" ").strip("\"") for _ in test_data]
            predict_pre_embeddings = torch.cat(get_embeddings(text_pre), dim=0).cuda() # N, D
            rank_pre = torch.cdist(predict_pre_embeddings, movie_embedding, p=2)
            rank_pre = rank_pre.argsort(dim = -1).argsort(dim = -1) # up return position #（N, M)
            # evaluation.draw(test_data, rank, rank_pre, movie_new_id_dict,)
            # evaluation.draw_ind(test_data, rank, rank_pre, movie_new_id_dict)
            
        # evaluation.draw_pop()
        # evaluation.prepare_data(train_dir, item_path)
        
        print('end load data', time.ctime(time.time()))
        arp = ARP_EVAL(rank, p, train_dir, item_path,
                    )
        aplt = APLT_EVAL(rank, p, train_dir, item_path,
                    )
        print('end load metric', time.ctime(time.time()))
        NDCG = []
        for topk in topk_list:
            S = 0
            for i in range(len(test_data)):
                target_movie = test_data[i]['output'].strip("\"")
                target_movie_id = movie_new_id_dict[target_movie]
                rankId = rank[i][target_movie_id].item()
                if rankId < topk:
                    S = S + (1 / math.log(rankId + 2))
            NDCG.append(S / len(test_data) / (1 / math.log(2)))
        HR = []
        for topk in topk_list:
            S = 0
            for i in range(len(test_data)):
                target_movie = test_data[i]['output'].strip("\"")
                target_movie_id = movie_new_id_dict[target_movie]
                rankId = rank[i][target_movie_id].item()
                if rankId < topk:
                    S = S + 1
            HR.append(S / len(test_data))

        ARP = []
        APLT = []
        for topk in topk_list:
            ARP_ = .0
            APLT_ = .0
            for i in range(len(test_data)):

                user_rank = rank[i]
                user_rec = user_rank.argsort()[:topk]
                ARP_ += arp.eval_user_metric(user_rec, topk)
                APLT_ += aplt.eval_user_metric(user_rec, topk)
            ARP.append(ARP_ / len(test_data))
            APLT.append(APLT_ / len(test_data))

        DIST = []
        dist = DIS_EVAL(rank, p, train_dir, item_path)
        for topk in topk_list:
            dist.get_predict_dis(test_data, rank, topk)
            DIST.append(dist.eval_metric())
        

        print('_' * 100)
        result_dict[p]["NDCG"] = NDCG
        result_dict[p]["HR"] = HR
        result_dict[p]["ARP"] = ARP
        result_dict[p]["APLT"] = APLT
        result_dict[p]["DIST"] = DIST
        print(result_dict[p])

    f = open(current_dir + './movie.json', 'w')    
    json.dump(result_dict, f, indent=4)




if __name__ == "__main__":
    fire.Fire(main)
