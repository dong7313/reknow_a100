from transformers import GenerationConfig, LlamaForCausalLM, LlamaTokenizer
import transformers
import torch
import os
import math
import json
# os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import argparse
import difflib
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import pandas as pd
from tqdm import tqdm
import fire
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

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
print(device)
import argparse

from metric.metric import *

def get_match_seq(real_id, seq_match):
    return seq_match['_'.join(map(str, real_id))] 
def get_distri(test_data,  input_dir):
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
        print('load ')

        with open('./data/game/Video_Games_5.json') as f:
            reviews = [json.loads(line) for line in f]
        items = set()
        for review in tqdm(reviews):
            items.add(review['asin'])
        item2id = dict()
        count = 0
        for item in items:
            item2id[item] = count
            count += 1
        # id2item = {}
        # for k,v in item2id.items():
        #     id2item[v] = k
        with open('./data/game/id_title_game', 'r') as json_file:
            id_title = json.load(json_file)  
        id2item = {}
        for k,v in id_title.items():
            id2item[v] = k
        df['history_item_id'] = df['history_item_id'].apply(eval)
        movie_id_list = [movie_id for sublist in df['history_item_id'] for movie_id in sublist]
        movie_count = Counter(movie_id_list)
        movie_len = sum([v for k, v in movie_count.items()])
        movie_count = {id:float(movie_count[item2id[id2item[movie]]]) / float(movie_len) for movie,id in movie_new_id_dict.items()}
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
    topk = int(len(dis) * top_k_scale)
    selected = set(i[0] for i in dis[:topk] + dis[-topk:])
    # print(selected)

   # movie_count_selected = [movie_count[movie_new_id_dict[movie]] for movie in selected if movie not in del_dict]
    movie_p_adj = []
    if method == 1:
        gamma = 0.5
        # movie_count_selected = [movie_count[movie_new_id_dict[movie]] for movie in selected if movie not in del_dict]
        min_movie = math.log(min([i for i in movie_count_selected if i]))
        max_movie = math.log(max(movie_count_selected))
        min_p = min(movie_p_list)
        max_p = max(movie_p_list)

        for idx,_ in enumerate(movie_p_list):
            if idx == 0:
                movie_p_adj.append(math.log(movie_count[idx]) - gamma * movie_p_list[idx]  if movie_count[0] and movie_p_list[idx] else 0)
                # movie_p_adj.append((math.log(movie_count[idx]) - min_movie) / (max_movie - min_movie) - gamma * (movie_p_list[idx] -min_p)/(max_p - min_p)  if movie_count[0] and movie_p_list[idx] else 0)
            else:
                movie_p_adj.append(math.log(movie_count[idx // 2]) - gamma * movie_p_list[idx]  if movie_count[idx // 2] and movie_p_list[idx] else 0)
                # movie_p_adj.append((math.log(movie_count[idx // 2]) - min_movie) / (max_movie - min_movie) - gamma * (movie_p_list[idx] -min_p)/(max_p - min_p) if movie_count[idx // 2] and movie_p_list[idx] else 0 )
        # movie_p_adj = [math.log(movie_count[idx // 2]) - movie_p_list[idx] if movie_count[idx // 2] and movie_p_list[idx] else 0 for idx,_ in enumerate(movie_p_list)  ]
        # draw_moti3(selected, dis, movie_p_adj, 'qwen_movie_moti3', movie_new_id_dict)
    

    elif method == 2:
        print('method2')
        '''method2  movie_p_adj:[]  movie_num * 2   ; movie_p_list[movie的概率] movie_num * 2 ; movie_count [movie的校准系数] movie_num; movie_cal movie_num'''
        movie_cal = []
        id_movie_dict = {v:k for k,v in movie_new_id_dict.items()}
        gamma = 1
        with open(os.path.join(working_dir, 'val_dis.json'), 'r') as json_file:
            movie_cal = json.load( json_file)
        movie_cal = {i[0]:i[1] for i in movie_cal  if i[1]}
        movie_p_adj = []
        for idx,_ in enumerate(movie_p_list):
            if idx == 0:
                movie_name = id_movie_dict[idx ]
                movie_p_adj.append(math.log(movie_count[idx]) - gamma * math.log(movie_cal[movie_name])  if movie_count[0] and movie_name in movie_cal else 0)
            else:
                movie_name = id_movie_dict[idx // 2]
                movie_p_adj.append(math.log(movie_count[idx // 2]) - gamma * math.log(movie_cal[movie_name])  if movie_count[idx // 2] and movie_name in movie_cal else 0)
    # cal for raw data
    for i, data in enumerate(tqdm(test_data)):
        cals = []
        real_cals = []
        true_index = -1
        cal = .0
        for idx, predict in enumerate(test_data[i]['predict']):
            if test_data[i]['output'] in test_data[i]['predict'][idx]:
                true_index = idx
            
            try:
                match_movie = predict.split("\"")[1]
                if match_movie in selected:
                    item_id = movie_new_id_dict[match_movie]
                    cal = movie_p_adj[item_id * 2]
                else:
                    match_movie, item_id, cal = '', '', .0
                # print(match_movie, item_id, cal)
            except:
                pass

            real_cals.append(test_data[i]['real_score'][idx] + cal * cal_scale)
            cals.append(cal)
        # if true_index != -1 :
        #     print(test_data[i]['real_score'], cals, real_cals, test_data[i]['predict'], test_data[i]['output'],true_index)
        sorted_output = sorted(list(zip(real_cals, test_data[i]['predict'])), key=lambda x: x[0], reverse=True)
        real_predict = [x[1] for x in sorted_output]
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
            'cal, cal_c,train, p ', cal, cal_c,math.log(movie_count[item_id]), movie_p_list[item_id * 2],
            # cal 实际校准， cal_c计算的校准 train计算的训练
            rt_p_frame[item_id * 2])
        elif method ==2:
          
            print(idx, movie, dis_, predict_dis[movie], out_dis[movie],
            after_dis[movie], 
            'cal, train, p ', cal,math.log(movie_count[idx]) if movie_count[idx] else 0, movie_cal[movie] if movie in movie_cal else 0 ,
            # cal 实际校准， cal_c计算的校准 train计算的训练
            rt_p_frame[item_id * 2])
     
        # except:
        #     pass
    
    # '''
    # draw_moti4(after_dis, predict_dis, output_file = 'llama_output')

    return test_data







def main(
    input_dir: str = '',
    current_dir: str = './data/game/',
    train_dir: str = './data/game/train.csv', 
    base_model: str = "meta-llama/Llama-2-7b-DELETE_ME",
    item_path: str = './data/game/title_id_game',
    inference_type: str = 'seq_cal',
    output_itemid_dir: str = './item_distribution/0_1024_50/item_id.json',
    cal_scale: float = 0.1,
    top_k_scale: float = 0.01,
    W: int = 80,
    M: int = 10,
    batch_num: int = 2,   
    method: int = 1,
):


    print(f"top_k_scale:{top_k_scale}, cal_scale:{cal_scale}")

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
    # model.to(device) 
    model.config.pad_token_id = tokenizer.pad_token_id = 0  # unk
    model.config.bos_token_id = 1
    model.config.eos_token_id = 2
    model.eval()
    import json


    if not os.path.exists(item_path):
        with open('./data/game/id_title_game', 'r') as json_file:
            items_dict_ = json.load(json_file)
        items_dict__ = {v:k for k, v in items_dict_.items()}
        with open(item_path, 'w') as f:
            json.dump(items_dict__, f, indent=4)     

    with open(item_path, 'r') as json_file:
        items_dict = json.load(json_file)
    item_dict = {}
    item_names = list(items_dict.keys())

    for id, v in enumerate(items_dict.keys()):
        item_dict[v] = id

    def batch(list, batch_size=1):
        chunk_size = (len(list) - 1) // batch_size + 1
        for i in range(chunk_size):
            yield list[batch_size * i: batch_size * (i + 1)]
    def create_movie_embedding():
        item_embedding = []
        for i, batch_input in tqdm(enumerate(batch(item_names, batch_num))):
            input = tokenizer(batch_input, return_tensors="pt", padding=True).to(device)
            input_ids = input.input_ids.to(device)
            attention_maDELETE_ME = input.attention_maDELETE_ME.to(device)
            outputs = model(input_ids, attention_maDELETE_ME=attention_maDELETE_ME, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            item_embedding.append(hidden_states[-1][:, -1, :].detach().cpu())
            # break
        item_embedding = torch.cat(item_embedding, dim=0)
        torch.save(item_embedding, current_dir + 'item_embedding.pt')
        print(item_embedding.shape, len(item_names))

    if not os.path.exists(current_dir + "./item_embedding.pt"):
        create_movie_embedding()

    result_dict = dict()
    p = input_dir
    result_dict[p] = {
        "NDCG": [],
        "HR": [],
    }

    # f = open(p, 'r')
    # import json
    # test_data = json.load(f)
    # f.close()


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


    
    if 'val' in input_dir:
        get_distri(test_data, input_dir)
    if inference_type == 'seq_cal':
        get_unsatis_results(test_data, input_dir, item_dict,  top_k_scale, cal_scale, method)
    text = [_["predict"][0].strip("\"") for _ in test_data]



    predict_embeddings = []

    for i, batch_input in tqdm(enumerate(batch(text, batch_num))):
        input = tokenizer(batch_input, return_tensors="pt", padding=True)
        input_ids = input.input_ids.to(device)
        attention_maDELETE_ME = input.attention_maDELETE_ME.to(device)
        outputs = model(input_ids, attention_maDELETE_ME=attention_maDELETE_ME, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        predict_embeddings.append(hidden_states[-1][:, -1, :].detach().cpu())
    
    predict_embeddings = torch.cat(predict_embeddings, dim=0).cuda()
    movie_embedding = torch.load(current_dir + "./item_embedding.pt").cuda()
    dist = torch.cdist(predict_embeddings, movie_embedding, p=2)
    # test_data = get_unsatis_results(test_data, movie_new_id_dict, cal_movies_scores, output_itemid_dir, tokenizer, movie_new_id_dict)

        
    rank = dist
    rank = rank.argsort(dim = -1).argsort(dim = -1)
    topk_list = [1,5,10]
        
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
            target_movie_id = item_dict[target_movie]
            rankId = rank[i][target_movie_id].item()
            if rankId < topk:
                S = S + (1 / math.log(rankId + 2))
        NDCG.append(S / len(test_data) / (1 / math.log(2)))
    HR = []
    for topk in topk_list:
        S = 0
        for i in range(len(test_data)):
            
            target_movie = test_data[i]['output'].strip("\"")
            target_movie_id = item_dict[target_movie]
            rankId = rank[i][target_movie_id].item()
            # print(target_movie_id, rank[i])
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
    print(DIST)

    print([result_dict[p]['NDCG'][0], result_dict[p]['HR'][0], result_dict[p]['ARP'][0], result_dict[p]['APLT'][0],
        result_dict[p]['NDCG'][1], result_dict[p]['HR'][1], result_dict[p]['ARP'][1], result_dict[p]['APLT'][1],
        result_dict[p]['NDCG'][2], result_dict[p]['HR'][2], result_dict[p]['ARP'][2], result_dict[p]['APLT'][2]])
    print([result_dict[p]['NDCG'][0], result_dict[p]['HR'][0], result_dict[p]['ARP'][0], result_dict[p]['DIST'][0][-1],
            result_dict[p]['NDCG'][1], result_dict[p]['HR'][1], result_dict[p]['ARP'][1], result_dict[p]['DIST'][1][-1],
            result_dict[p]['NDCG'][2], result_dict[p]['HR'][2], result_dict[p]['ARP'][2], result_dict[p]['DIST'][2][-1]
])

    print(result_dict[p])

if __name__ == "__main__":
    fire.Fire(main)
