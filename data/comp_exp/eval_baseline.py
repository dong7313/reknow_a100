import json
import json
import numpy as np
from DELETE_MElearn.metrics import ndcg_score
from collections import defaultdict
import fire
import os
def main(
    model: str = 'fea_rec',
    dataset: str = 'movie'):
    # for model in ['bert_4_rec', 'caser', 'fea_rec', 'gru_4_rec',  'sasrec' ]:
    # for model in ['bert_4_rec',  'fea_rec', 'sasrec','gru_4_rec']:
    for model in ['sasrec']:
        # for dataset in ['movie', 'game']:
        for dataset in ['movie']:

            with open(f'./exp/{dataset}/1024/{model}/test_5000_with_predict.json', 'r') as json_file:
                experiment_results = json.load(json_file)

            with open(f'../../../DataLLMRec/{dataset}/train.json', 'r') as json_file:
                training_data = json.load(json_file)
            print('load train')

            def calculate_ndcg_and_hit_rate(experiment_results, topk):
                ndcg_scores = []
                hit_rates = []

                for key in experiment_results["item_id"]:
                    ground_truth = experiment_results["item_id"][key]
                    predicted_items = experiment_results["item_id_list"][key][:topk]

                        
                    # # NDCG计算
                    # relevance = [1 if item == ground_truth else 0 for item in predicted_items]
                    # ideal_relevance = sorted(relevance, reverse=True)

                    # # 将输入转换为二维数组
                    # relevance = np.array([relevance])
                    # ideal_relevance = np.array([ideal_relevance])

                    # # 计算NDCG
                    # ndcg = ndcg_score(ideal_relevance, relevance)
                    # ndcg_scores.append(ndcg)


                    # NDCG 计算
                    dcg = 0
                    for rank, item in enumerate(predicted_items):
                        if item == ground_truth:
                            dcg += 1 / np.log2(rank + 2)  # DCG 公式

                    # 计算 IDCG（假设 ground_truth 是唯一的正样本，且排在第一位）
                    ideal_dcg = 1 / np.log2(1 + 1)  # IDCG 公式

                    # 计算 NDCG
                    ndcg = dcg / ideal_dcg if ideal_dcg != 0 else 0






                    # dcg = 0
                    # for rank, item in enumerate(predicted_items):
                    #     if item == ground_truth:
                    #         dcg += 1 / np.log2(rank + 2)
                    
                    # # Calculate IDCG at K (ideal DCG assuming perfect ranking)
                    # ideal_dcg = 0
                    # for rank, item in enumerate(predicted_items):
                    #     if item == ground_truth:
                    #         ideal_dcg += 1 / np.log2(rank + 2)
                    # ndcg = dcg / ideal_dcg if ideal_dcg != 0 else 0

                    ndcg_scores.append(ndcg)
        


                    # Hit Rate计算
                    hit_rate = 1 if ground_truth in predicted_items else 0
                    hit_rates.append(hit_rate)

                    # 计算ks散度

                       
                predict_dis = defaultdict(int)
                for key in experiment_results["item_id"]:                       
                    predicted_items = experiment_results["item_id_list"][key][:topk]
                    for i in predicted_items:
                        predict_dis[i] += 1

                total_predict = sum(predict_dis.values())

                if dataset == 'movie':
                    current_dir = '/home/data2/xiaoyu/exp_test/BIGRec/data/movie/'
                else:
                    current_dir = '/home/data2/xiaoyu/exp_test/BIGRec/data/game/'
                pop_items = json.load(open(os.path.join(current_dir, 'pop_items.json')))
                data_transaction = sum(pop_items.values())
                train_dis = np.array([float(v) / float(data_transaction) for k,v in pop_items.items()])
                predict_dis = np.array([float(predict_dis[k]) / float(total_predict) for k,v in pop_items.items()])
    
                epsilon=1e-10
                P_smooth = train_dis + epsilon
                Q_smooth = predict_dis + epsilon   
                P_smooth /= P_smooth.sum()
                Q_smooth /= Q_smooth.sum()
                M = 0.5 * (P_smooth + Q_smooth)
                js_result = 0.5 * (np.sum(P_smooth * np.log(P_smooth / M)) + np.sum(Q_smooth * np.log(Q_smooth / M)))

                avg_ndcg = np.mean(ndcg_scores)
                avg_hit_rate = np.mean(hit_rates)

                # return avg_ndcg, avg_hit_rate
                return avg_ndcg, avg_hit_rate, js_result

            # 计算topk=1,5,10的NDCG和Hit Rate
            ndcg_1, hit_rate_1, js_result1 = calculate_ndcg_and_hit_rate(experiment_results, 1)
            ndcg_5, hit_rate_5, js_result2 = calculate_ndcg_and_hit_rate(experiment_results, 5)
            ndcg_10, hit_rate_10, js_result3 = calculate_ndcg_and_hit_rate(experiment_results, 10)


            print('cal ndcg')
            def calculate_arp(experiment_results, training_data, topk):
                # 统计训练集中每个item的出现频率
                if not os.path.exists('item_freq.json'):
                    item_freq = defaultdict(int)
                    for entry in training_data:
                        history_movie_ids = eval(entry["history_movie_id"])
                        for movie_id in history_movie_ids:
                            item_freq[movie_id] += 1
                    with open('item_freq.json', 'w') as f:
                        json.dump(item_freq, f, indent=4)
                
                with open(f'item_freq.json', 'r') as json_file:
                    item_freq = json.load(json_file)
                arp_scores = []

                for key in experiment_results["item_id"]:
                    predicted_items = experiment_results["item_id_list"][key][:topk]
                    # ARP计算
                    arp = np.mean([item_freq.get(item, 0) for item in predicted_items])
                    arp_scores.append(arp)

                avg_arp = np.mean(arp_scores)
                return avg_arp

            # 计算topk=1,5,10的ARP
            arp_1 = calculate_arp(experiment_results, training_data, 1)
            arp_5 = calculate_arp(experiment_results, training_data, 5)
            arp_10 = calculate_arp(experiment_results, training_data, 10)
            print('arp')
            def calculate_aplt(experiment_results, training_data, topk):
 
                
                with open(f'item_freq.json', 'r') as json_file:
                    item_freq = json.load(json_file)



                # 按交互频次排序
                sorted_items = sorted(item_freq.items(), key=lambda x: x[1], reverse=True)
                total_interactions = sum(item_freq.values())

                # 找到后20%的长尾物品
                cumulative_interactions = 0
                long_tail_items = set()
                for item, freq in reversed(sorted_items):
                    cumulative_interactions += freq
                    long_tail_items.add(item)
                    if cumulative_interactions >= 0.2 * total_interactions:
                        break

                aplt_scores = []

                for key in experiment_results["item_id"]:
                    predicted_items = experiment_results["item_id_list"][key][:topk]
                    # 计算推荐列表中长尾物品的比例
                    long_tail_count = sum(1 for item in predicted_items if item in long_tail_items)
                    aplt = long_tail_count / topk
                    aplt_scores.append(aplt)

                avg_aplt = np.mean(aplt_scores)
                return avg_aplt

            # 计算topk=1,5,10的APLT
            aplt_1 = calculate_aplt(experiment_results, training_data, 1)
            aplt_5 = calculate_aplt(experiment_results, training_data, 5)
            aplt_10 = calculate_aplt(experiment_results, training_data, 10)
            results = {'model':model,
                    'dataset':dataset,
                "NDCG@1": ndcg_1,
                "Hit Rate@1": hit_rate_1,
                "ARP@1": arp_1,
                "APLT@1": js_result1,
                "NDCG@5": ndcg_5,
                "Hit Rate@5": hit_rate_5,
                "ARP@5": arp_5,
                "APLT@5":js_result2,
                "NDCG@10": ndcg_10,
                "Hit Rate@10": hit_rate_10,
                "ARP@10": arp_10,
                "APLT@10": js_result3,
            }

            print(json.dumps(results, indent=4))
if __name__ == "__main__":
    fire.Fire(main)
