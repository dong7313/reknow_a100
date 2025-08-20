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
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from draw import *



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

def get_dir(input_dir):
    if 'multi_game' in input_dir:
        working_dir, training_path = './item_distribution/game_llama/0_2048_50_game_llama/', "./data/game/train.csv"
    elif 'multi' in input_dir:
        working_dir, training_path = './item_distribution/0_1024_50/', "./data/movie/train.csv"
    elif 'qwen_game' in input_dir:
        working_dir, training_path = './item_distribution/qwen_game/', "./data/game/train.csv"
    elif 'qwen_movie' in input_dir:
        working_dir, training_path= './item_distribution/qwen_movie/', "./data/movie/train.csv"
    else:
        working_dir = os.path.join('item_distribution', input_dir.split('/')[-1])
    return working_dir
def get_distri(test_data,  input_dir, output_file = 'moti1_png'):
    #找到output的分布和predict的分布差距比较大的几个item
    predict_dis = defaultdict(int)
    test_dis = defaultdict(int)
    for i in range(len(test_data)):
        try:
            rec = test_data[i]['predict'][0].split('\"')[1]
            output = test_data[i]['output'].split('\"')[1]
            predict_dis[rec] += 1
            test_dis[output] += 1
        except:
            pass
    dis = []
    movie_cal = []
    len_pre_fre = sum(predict_dis.values())
    for id, fre in test_dis.items():
        pre_fre = predict_dis[id] if id in predict_dis else 0
        dis.append([id, pre_fre - fre])
        movie_cal.append([id, float(pre_fre) / float(len_pre_fre)])

    for id, pre_fre in predict_dis.items():
        fre = test_dis[id] if id in test_dis else 0
        dis.append([id, pre_fre - fre])
        movie_cal.append([id, float(pre_fre) / float(len_pre_fre)])
    dis = sorted(dis, key = lambda x:x[1])
    # print()
    # draw_moti1(test_dis, predict_dis, 'qwen_movie_before1')
    # sys.exit()
    # print('done draw')

    if 'multi_game' in input_dir:
        working_dir = './item_distribution/game_llama/0_2048_50_game_llama/'
    elif 'multi' in input_dir:
        working_dir = './item_distribution/0_1024_50/'
    elif 'qwen_game' in input_dir:
        working_dir = './item_distribution/qwen_game/'
    elif 'qwen_movie' in input_dir:
        working_dir = './item_distribution/qwen_movie/'
    # with open(working_dir + 'dis.json', 'w') as json_file:
    #     json.dump(dis, json_file, indent=4)

    with open(os.path.join(working_dir, 'val_dis.json'), 'w') as json_file:
        json.dump(movie_cal, json_file, indent=4)


def draw_moti4_(input_dir, test_data):
    working_dir = get_dir(input_dir)
    with open(os.path.join(working_dir, 'after_dis.json'), 'r') as json_file:
        after_dis = json.load( json_file)


    predict_dis = defaultdict(int)

    out_dis = defaultdict(int)
    for i in range(len(test_data)):
        try:
            rec = test_data[i]['predict'][0].split('\"')[1]
            predict_dis[rec] += 1
            
            out_dis[test_data[i]['output'].strip("\"")] += 1
        except:
            pass
    draw_moti4(after_dis, predict_dis, out_dis, output_file = 'llama_movie_output')

def get_unsatis_results(test_data, input_dir, movie_new_id_dict, top_k_scale, cal_scale, method):

    if 'multi_game' in input_dir:
        working_dir, training_path = './item_distribution/game_llama/0_2048_50_game_llama/', "./data/game/train.csv"
    elif 'multi' in input_dir:
        working_dir, training_path = './item_distribution/0_1024_50/', "./data/movie/train.csv"
    elif 'qwen_game' in input_dir:
        working_dir, training_path = './item_distribution/qwen_game/', "./data/game/train.csv"
    elif 'qwen_movie' in input_dir:
        working_dir, training_path= './item_distribution/qwen_movie/', "./data/movie/train.csv"
    else:
        working_dir = os.path.join('item_distribution', input_dir.split('/')[-1])
    
    # train distribution
    
    if not os.path.exists(os.path.join(working_dir, 'movie_count.json')):
        df = pd.read_csv(training_path)
        print('load movie_count')

        f = open('./data/movie/movies.dat', 'r', encoding='ISO-8859-1')
        movies = f.readlines()
        movie_names = [_.split('::')[1].strip("\"") for _ in movies]
        movie_ids = [int(_.split('::')[0].strip("\"")) for _ in movies]
        movie_dict = dict(zip(movie_names, movie_ids))
        # id2item = {}
        # for k,v in item2id.items():
        #     id2item[v] = k

        df['history_movie_id'] = df['history_movie_id'].apply(eval)
        movie_id_list = [movie_id for sublist in df['history_movie_id'] for movie_id in sublist]
        movie_count = Counter(movie_id_list)
        movie_len = sum([v for k, v in movie_count.items()])
        movie_count = {id:float(movie_count[str(movie_dict[movie])]) / float(movie_len) for movie,id in movie_new_id_dict.items()}
        with open(os.path.join(working_dir, 'movie_count.json'), 'w') as json_file:
            json.dump(movie_count, json_file, indent=4)
    
    with open(os.path.join(working_dir,'./movie_count.json'), 'r') as json_file:
        movie_count = json.load(json_file)
    movie_count = {int(k): v for k, v in movie_count.items()}

    # with open(os.path.join(working_dir,'./movie_p_adj.json'), 'r') as json_file:
    #     movie_p_adj = json.load(json_file)
    with open(os.path.join(working_dir, 'probability_all.json'), 'r') as json_file:
        rt_p_frame = json.load(json_file) 

    movie_p_list = [] 
    alpha = 0.2
    gamma = 0.5
    movie_count_selected = []
    for movie_idx, movie in enumerate(rt_p_frame): 
        temp = []
        
        if sum(movie) ==.0:
            movie_p_list.append(.0)
            movie_count_selected.append(0)
            continue 
        for idx, p in enumerate(movie[1:]):
            if p < 0.3:
                temp.append(math.log(p) * (alpha ** idx))
        movie_p_list.append(sum(temp) )
        movie_count_selected.append(movie_count[movie_idx // 2])
    with open(os.path.join(working_dir,'dis.json'), 'r') as json_file:
        dis = json.load(json_file)
    # topk = int(len(dis) * 0.5 * top_k_scale * 0.05)
    print(len(dis))
    top_k_scale = 0.05
    topk = int(len(dis) * top_k_scale)
    print('topk', topk)
    selected = set(i[0] for i in dis[:topk] + dis[-topk:])
    print(selected)



       
    
    movie_p_adj = []


    del_dict = ['March of the Penguins (2005)', "Sweet Sweetback's Baadasssss Song (1971)"]
    
    
    if method == 1:
        # gamma= 0.1
        gamma = 0.5
        # movie_count_selected = [movie_count[movie_new_id_dict[movie]] for movie in selected if movie not in del_dict]
        min_movie = math.log(min([i for i in movie_count_selected if i]))
        max_movie = math.log(max(movie_count_selected))
        min_p = min(movie_p_list)
        max_p = max(movie_p_list)

        for idx,_ in enumerate(movie_p_list):
            if idx == 0:
                movie_p_adj.append(cal_scale *math.log(movie_count[idx]) - gamma * movie_p_list[idx]  if movie_count[0] and movie_p_list[idx] else 0)
                # movie_p_adj.append((math.log(movie_count[idx]) - min_movie) / (max_movie - min_movie) - gamma * (movie_p_list[idx] -min_p)/(max_p - min_p)  if movie_count[0] and movie_p_list[idx] else 0)
            else:
                movie_p_adj.append(cal_scale *math.log(movie_count[idx // 2]) - gamma * movie_p_list[idx]  if movie_count[idx // 2] and movie_p_list[idx] else 0)
                # movie_p_adj.append((math.log(movie_count[idx // 2]) - min_movie) / (max_movie - min_movie) - gamma * (movie_p_list[idx] -min_p)/(max_p - min_p) if movie_count[idx // 2] and movie_p_list[idx] else 0 )
        # movie_p_adj = [math.log(movie_count[idx // 2]) - movie_p_list[idx] if movie_count[idx // 2] and movie_p_list[idx] else 0 for idx,_ in enumerate(movie_p_list)  ]
        # draw_moti3(selected, dis, movie_p_adj, 'qwen_movie_moti3_1', movie_new_id_dict)
        # sys.exit()

    elif method == 2:
        print('method2')
        '''method2  movie_p_adj:[]  movie_num * 2   ; movie_p_list[movie的概率] movie_num * 2 ; movie_count [movie的校准系数] movie_num; movie_cal movie_num'''
        movie_cal = []
        id_movie_dict = {v:k for k,v in movie_new_id_dict.items()}
        gamma = 1
        with open(os.path.join(working_dir, 'val_dis.json'), 'r') as json_file:
            movie_cal = json.load( json_file)
        movie_cal = {i[0]:i[1] for i in movie_cal if i[1]}
        # print(movie_cal)
        movie_p_adj = []
        for idx,_ in enumerate(movie_p_list):
            if idx == 0:
                movie_name = id_movie_dict[idx ]
                movie_p_adj.append(math.log( cal_scale *movie_count[idx]) - gamma * math.log(movie_cal[movie_name])  if movie_count[0] and movie_name in movie_cal else 0)
            else:
                movie_name = id_movie_dict[idx // 2]
                movie_p_adj.append(math.log(cal_scale * movie_count[idx // 2]) - gamma * math.log(movie_cal[movie_name])  if movie_count[idx // 2] and movie_name in movie_cal else 0)
    # cal for raw data
    for i, data in enumerate(tqdm(test_data)):
        cals = []
        real_cals = []
        true_index = -1
        cal = .0
        for idx, predict in enumerate(test_data[i]['predict']):
            if test_data[i]['output'] in test_data[i]['predict'][idx]:
                true_index = idx
            
            # try:
            match_movie = predict.split("\"")[1]
            if match_movie in selected:
                item_id = movie_new_id_dict[match_movie]
                cal = movie_p_adj[item_id * 2]
            else:
                match_movie, item_id, cal = '', '', .0
            # print(match_movie, item_id, cal)
            # except:
            #     pass

            real_cals.append(test_data[i]['real_score'][idx] + cal )
            cals.append(cal)
        # if true_index != -1 and not all(x!=0 for x in cals):
        sorted_output = sorted(list(zip(real_cals, test_data[i]['predict'])), key=lambda x: x[0], reverse=True)
        real_predict = [x[1] for x in sorted_output]
        
        # if not all(x!=0 for x in cals):
        #     print(test_data[i], cals, real_cals, test_data[i]['predict'], real_predict, test_data[i]['output'],true_index)

        
        test_data[i]['cals'] = cals
        test_data[i]['real_cals'] = real_cals
        test_data[i]['predict_pre'] = test_data[i]['predict']
        test_data[i]['predict'] = real_predict
        # if test_data[i]['predict'][0].split('\"')[1] == "Sixth Sense, The (1999)":
        #     print(real_cals,test_data[i]['predict'])


    # caculate ind item 
    # '''
    predict_dis = defaultdict(int)
    after_dis = defaultdict(int)
    out_dis = defaultdict(int)
    for i in range(len(test_data)):
        try:
            rec = test_data[i]['predict_pre'][0].split('\"')[1]
            output = test_data[i]['predict'][0].split('\"')[1]
            predict_dis[rec] += 1
            after_dis[output] += 1
            out_dis[test_data[i]['output'].strip("\"")] += 1
        except:
            pass


    dis = sorted(dis, key = lambda x:x[1], reverse = True)
    topk = int(len(dis) * 0.001)
    movie_count[0] = .0002
    selected = [i for i in dis[:topk] + dis[-topk:]]
    for idx, (movie, dis_) in enumerate(selected):
        # 
        # if movie in ['Nightmare on Elm Street, A (2003)', 'Talk to Her (Habla con ella) (2002)']:
        #     continue
        item_id = movie_new_id_dict[movie]
        cal = movie_p_adj[item_id * 2]
        print('\n')
        # try:

        movie_p = rt_p_frame[item_id * 2]
        temp = []
        for idx, p in enumerate(movie_p[1:]):
            if p < 0.3:
                temp.append(math.log(p) * (alpha ** idx))
        cal_c = sum(temp)
        if method ==1 :
        # print(movie_count[item_id], movie, len(movie_count), len(movie_new_id_dict))
            print(idx, movie, dis_, predict_dis[movie], out_dis[movie],
            after_dis[movie], 
            'train_p, p: ', # train_p是训练的分数 p是我的分数
            (math.log(movie_count[item_id]) - min_movie) / (max_movie - min_movie),
            (movie_p_list[item_id * 2] -min_p)/(max_p - min_p),
            'cal, train, p ', cal, math.log(movie_count[item_id]), movie_p_list[item_id * 2],
            # cal 实际校准， cal_c计算的校准 train计算的训练
            rt_p_frame[item_id * 2])
        elif method ==2:
          
            print(idx, movie, dis_, predict_dis[movie], out_dis[movie],
            after_dis[movie], 
            'cal, train, p ', cal,math.log(movie_count[idx]), math.log(movie_cal[movie]) if movie in movie_cal else 0 ,
            # cal 实际校准， cal_c计算的校准 train计算的训练
            rt_p_frame[item_id * 2])
     
        # except:
        #     pass
    
    # '''


    with open(os.path.join(working_dir,'after_dis.json'), 'w') as json_file:
        json.dump(after_dis, json_file, indent=4)

    return test_data



def div_cov(id_list, movie_category_dict):
    previous_category = set()
    div_list = []
    for i in id_list:
        i_category = set(movie_category_dict[i])
        union = previous_category.union(i_category)
        intersection = previous_category.intersection(i_category)
        jaccard_similarity = len(intersection) / len(union)
        div_list.append((1 - jaccard_similarity)/len(id_list))
        previous_category = union
    return sum(div_list), len(previous_category)

def draw_all():
    def get_data(file):
        f = open(  file, 'r')
        test_data = json.load(f)
        f.close()

        test_data1 = []
        for i in test_data:
            if 'predict' in i:
                test_data1.append(i)

        predict_dis1 = defaultdict(int)
        test_dis = defaultdict(int)
        for i in range(len(test_data1)):
            try:
                rec = test_data[i]['predict'][0].split('\"')[1]
                output = test_data[i]['output'].split('\"')[1]
                predict_dis1[rec] += 1
                test_dis[output] += 1
            except:
                pass
        return test_dis, predict_dis1
    test_dis, predict_dis1 = get_data('movie_result/multi/movie_50_seq_constrain_base_4_0.0_20_80_test2048.json')
    test_dis, predict_dis2 = get_data('movie_result/multi/movie_50_seq_constrain_base_4_0.0_20_80_test4096.json')
    test_dis, predict_dis3 = get_data('movie_result/multi/movie_50_seq_constrain_base_4_0.0_20_80_test7440.json')
    test_dis, predict_dis4 = get_data('movie_result/qwen_movie/movie_50_1024_base_base_4_0.0_20_80.json')

    draw_moti_adddata(test_dis, predict_dis1,predict_dis2, predict_dis3, predict_dis4)
    sys.exit()

def main(
    input_dir: str = '',
    current_dir: str = './data/movie/',
    train_dir: str = './data/movie/valid.csv', 
    base_model: str = "meta-llama/Llama-2-7b-DELETE_ME",
    item_path: str = './data/movie/movies.dat',
    inference_type: str = 'seq_cal',
    output_itemid_dir: str = './item_distribution/0_1024_50/item_id.json',
    cal_scale: float = 0.5,
    top_k_scale: float = 0.005,
    W: int = 80,
    M: int = 10,
    batch_num: int = 16,
    method: int = 1,
):

    # draw_all()

    print(f"top_k_scale:{top_k_scale}, cal_scale:{cal_scale}, inference_type:{inference_type}")

    if 'llama' in base_model:
        tokenizer = LlamaTokenizer.from_pretrained(base_model)
        
        model = LlamaForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
                base_model,
                trust_remote_code=True,
                device_map='auto',
            )
        tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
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
    
    movie_categories_multi = [_.split('::')[2].rstrip("\n").split('|') for _ in movies]
    movie_categories = [[_[0]] for _ in movie_categories_multi]
    movie_category_dict = dict(zip(movie_ids, movie_categories))
  
    
    movie_new_id_dict = {movie:i for i, movie in enumerate(movie_names)}
    result_dict = dict()
    def create_movie_embedding():
        item_embedding = []
        for i, batch_input in tqdm(enumerate(batch(movie_names, batch_num))):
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
    p = input_dir
    result_dict[p] = {
        "NDCG": [],
        "HR": [],
    }
    # if inference_type == 'base':
    f = open(p, 'r')
    test_data = json.load(f)
    f.close()

    test_data_ = []
    for i in test_data:
        if 'predict' in i:
            test_data_.append(i)
    test_data = test_data_
    print(len(test_data
                ))

    





    # get_distri(test_data, input_dir)
    
    # draw_moti4_(input_dir, test_data)
    # sys.exit()

    # if inference_type == 'seq_cal':

    #     cal_movies_scores = []
    #     with open(output_itemid_dir, 'r') as json_file:
    #         items_save = json.load(json_file)  
    #     items_save_ = []
    #     for id, tokens_ids, tokens, tokens_ids_, tokens_, movie in items_save:
    #         items_save_.append([id, tokens_ids, tokens, movie])
    #         items_save_.append([id, tokens_ids_, tokens_, movie])
    #     items_save = items_save_
    #     with open(os.path.join(os.path.dirname(output_itemid_dir),'movie_p_adj.json'), 'r') as json_file:
    #         movie_p_adj = json.load(json_file)
    #     cal_movies_scores = {int(id): movie_p_adj[idx] for idx, (id, _, _, title) in enumerate(items_save)}
    #     test_data = get_unsatis_results(test_data, movie_new_id_dict, cal_movies_scores, output_itemid_dir, tokenizer, movie_new_id_dict)

    # elif inference_type == 'seq_load':
    #     with open(p.replace('.json', f'_{cal_scale}_cal.json'), 'r') as json_file:
    #         test_data = json.load(json_file)
    
    # # draw moti1 
    # get_distri(test_data,input_dir, 'qwen_movie_before')
    # draw moti3
    # get_unsatis_results(test_data, input_dir, movie_new_id_dict,  top_k_scale, cal_scale)


    
    if 'val' in input_dir:
        get_distri(test_data, input_dir)

    if inference_type == 'seq_cal':
        get_unsatis_results(test_data, input_dir, movie_new_id_dict,  top_k_scale, cal_scale, method)
    text = [_["predict"][0].strip(" ").strip("\"") for _ in test_data]


    # #找到output的分布和predict的分布差距比较大的几个item
    # predict_dis = defaultdict(int)
    # test_dis = defaultdict(int)
    # for i in range(len(test_data)):
    #     try:
    #         rec = test_data[i]['predict'][0].split('\"')[1]
    #         output = test_data[i]['output'].split('\"')[1]
    #         predict_dis[rec] += 1
    #         test_dis[output] += 1
    #     except:
    #         pass
    # dis = []
    # for id, fre in test_dis.items():
    #     pre_fre = predict_dis[id] if id in predict_dis else 0
    #     dis.append([id, pre_fre - fre])

    # dis = sorted(dis, key = lambda x:x[1], reverse = True)
    # for i in dis[:10]:
    #     print(i)
  



    movie_embedding = []
    def get_embeddings(texts):
        predict_embeddings_ = []

        for i, batch_input in tqdm(enumerate(batch(texts, batch_num))):
      
            input = tokenizer(batch_input, return_tensors="pt", padding=True).to(device)
            input_ids = input.input_ids
            attention_maDELETE_ME = input.attention_maDELETE_ME
            outputs = model(input_ids, attention_maDELETE_ME=attention_maDELETE_ME, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            predict_embeddings_.append(hidden_states[-1][:, -1, :].detach().cpu())
        return predict_embeddings_
    print('start')
    
    predict_embeddings = torch.cat(get_embeddings(text), dim=0).cuda() # N, D
    movie_embedding = torch.load(current_dir + "./movie_embedding.pt").cuda() # M, D
    dist = torch.cdist(predict_embeddings, movie_embedding, p=2)


    rank = dist
    rank = rank.argsort(dim = -1).argsort(dim = -1) # up return position #（N, M)
    topk_list = [1,  5, 10,]
    print('start eval', time.ctime(time.time()))
            
    # evaluation = Evaluation(rank, p, train_dir, item_path,)
    # evaluation.draw_pop()
    # evaluation.prepare_data(train_dir, item_path)
    


    # # 看一下哪些case掉下去了
    # text_pre = [_["predict_pre"][0].strip(" ").strip("\"") for _ in test_data]
    # predict_embeddings = torch.cat(get_embeddings(text_pre), dim=0).cuda() # N, D
    # dist_pre = torch.cdist(predict_embeddings, movie_embedding, p=2)
    # rank_pre = dist_pre.argsort(dim = -1).argsort(dim = -1)
    # for i in range(len(test_data)):
    #     target_movie = test_data[i]['output'].strip("\"")
    #     target_movie_id = movie_new_id_dict[target_movie]
    #     rankId = rank[i][target_movie_id].item()
    #     rankId_pre = rank_pre[i][target_movie_id].item()


    #     if rankId < 1 and rankId_pre >= 1:
    #         print(test_data[i], )
    #     # if rankId >= 1 and rankId_pre < 1:
    #     #     print(test_data[i]['output'])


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
    # dist.cal_training_testing(test_data, movie_dict)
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
    # print(result_dict[p]['DIST'])
    print([result_dict[p]['NDCG'][0], result_dict[p]['HR'][0], result_dict[p]['ARP'][0], result_dict[p]['DIST'][0][-1],
            result_dict[p]['NDCG'][1], result_dict[p]['HR'][1], result_dict[p]['ARP'][1], result_dict[p]['DIST'][1][-1],
            result_dict[p]['NDCG'][2], result_dict[p]['HR'][2], result_dict[p]['ARP'][2], result_dict[p]['DIST'][2][-1]
])

#     print([result_dict[p]['NDCG'][0], result_dict[p]['HR'][0], result_dict[p]['ARP'][0], result_dict[p]['APLT'][0],
#             result_dict[p]['NDCG'][1], result_dict[p]['HR'][1], result_dict[p]['ARP'][1], result_dict[p]['APLT'][1],
#             result_dict[p]['NDCG'][2], result_dict[p]['HR'][2], result_dict[p]['ARP'][2], result_dict[p]['APLT'][2]
# ])
    # json.dump(result_dict, f, indent=4)




if __name__ == "__main__":
    fire.Fire(main)
