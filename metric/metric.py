__version__ = '0.0.0'
__author__ = 'xiaoyu'

import operator
import numpy as np
import pandas as pd
from collections import Counter, defaultdict, OrderedDict
import json
import os
import time
from numpy.linalg import norm
import matplotlib.pyplot as plt


class Evaluation():
    initialized = False
    def __init__(self, rank, test_dir, train_dir, item_path,
                    transac_ratio = 0.8):

        self.current_dir = os.path.dirname(train_dir)
        if not os.path.exists(os.path.join(self.current_dir, 'long_items.json')):
            self.prepare_data(train_dir, item_path)

            
        self.load_data(train_dir, item_path, transac_ratio)
        Evaluation.initialized = True 
        

    def prepare_data(self, train_dir, item_path, transac_ratio = 0.8):
        self.get_moive_dict(item_path)
        self.get_train_dis(train_dir)
        
        self.get_long_tail_item(train_dir, transac_ratio)
        # self.pop_items, self_long_items, self.shot_items
        
        with open(os.path.join(self.current_dir, 'pop_items.json'), 'w') as f:
            json.dump(self.pop_items, f, indent=4)
        with open(os.path.join(self.current_dir, 'long_items.json'), 'w') as f:
            json.dump(list(self.long_items), f, indent=4)
        with open(os.path.join(self.current_dir, 'shot_items.json'), 'w') as f:
            json.dump(list(self.shot_items), f, indent=4)

        print('done preparation')

    def load_data(self, train_dir, item_path, transac_ratio = 0.8):
        self.pop_items = json.load(open(os.path.join(self.current_dir, 'pop_items.json')))

        self.data_transaction = sum(self.pop_items.values())
        pop_items = {}
        for item, fre in self.pop_items.items():
            # pop_items[int(item)] = float(fre) / float(self.data_transaction)
            pop_items[int(item)] = fre
        self.pop_items = OrderedDict(pop_items)
        self.long_items = set(json.load(open(os.path.join(self.current_dir, 'long_items.json'))))
        self.shot_items = set(json.load(open(os.path.join(self.current_dir, 'shot_items.json'))))
        print('done load data')

    def get_moive_dict(self, item_path):
        if 'movie' in item_path:

            f = open(item_path, 'r', encoding='ISO-8859-1')
            movies = f.readlines()
            movie_names = [_.split('::')[1].strip("\"") for _ in movies]
            movie_ids_eval = [_ for _ in range(len(movie_names))]
            movie_ids = [_.split('::')[0] for _ in movies]

            self.names_id_dict = dict(zip(movie_names, movie_ids_eval)) #name, movie 序列
            self.id_names_dict = dict(zip(movie_ids, movie_names))

            self.movie_dict = dict(zip(movie_names, movie_ids)) #name movie编号
        elif 'game' in item_path:
        


            with open(item_path, 'r') as json_file:
                items_dict = json.load(json_file)
            item_dict = {}
            item_names = list(items_dict.keys())
                    
            for id, v in enumerate(items_dict.keys()):
                item_dict[v] = id
            # f = open(item_path, 'r')
            # items = f.readlines()
            # item_names = [_.split('\t')[0].strip("\"\n").strip(" ") for _ in items]
            # item_ids = [_ for _ in range(len(item_names))]
            # item_dict = dict()
            # for i in range(len(item_names)):
            #     if item_names[i] not in item_dict:
            #         item_dict[item_names[i]] = [item_ids[i]]
            #     else:   
            #         item_dict[item_names[i]].append(item_ids[i])
            self.names_id_dict = item_dict

    def get_long_tail_item(self, train_dir, transac_ratio):
        self.get_short_items(train_dir, transac_ratio)
        self.long_items = set(self.names_id_dict.values()) ^ set(self.shot_items)
        # self.long_items = set(self.movie_dict.values()) ^ set(self.shot_items)


    def get_short_items(self, train_dir, transac_ratio):
        short_head_limit = self.data_transaction * transac_ratio
        self.shot_items = []
        for movie_id, pop in self.pop_items_sorted:
            self.shot_items.append(movie_id)
            short_head_limit -= pop
            if short_head_limit <= 0:
                break

    def trans_movie_id(self, sublist):
        return [self.names_id_dict[self.id_names_dict[movie]] for movie in sublist]

    def get_train_dis(self, training_path):
        df = pd.read_csv(training_path)
        # df['history_movie_id'] = df['history_movie_id'].apply(eval)
        if 'movie' in training_path:
            df['history_movie_id'] = df['history_movie_id'].apply(lambda x: self.trans_movie_id(eval(x)))
            movie_id_list = [int(movie_id) for sublist in df['history_movie_id'] for movie_id in sublist]

        else:
            movie_id_list = [int(movie_id) for sublist in df['history_item_id'] for movie_id in eval(sublist)]

        self.data_transaction = len(movie_id_list)
        self.pop_items = OrderedDict(dict(Counter(movie_id_list)))
        self.pop_items_sorted = sorted(self.pop_items.items(), key=lambda x: x[1], reverse=True)
    
    def draw(self, test_data, rank, rank_pre, movie_new_id_dict):
        group_num = 5
        predict_dis = defaultdict(int)
        test_dis = defaultdict(int)
        predict_pre_dis = defaultdict(int)

        for i in range(len(test_data)):
            user_rank = rank[i]
            user_rec = user_rank.argsort()[:4]
            target_movie = test_data[i]['output'].strip("\"")
            target_movie_id = movie_new_id_dict[target_movie]
            test_dis[target_movie_id] += 4
            for rec in user_rec:
                predict_dis[rec.item()] += 1
            user_rank_pre = rank_pre[i]
            user_rec_pre = user_rank_pre.argsort()[:4]
            for rec in user_rec_pre:
                predict_pre_dis[rec.item()] += 1



        popularity_dict = self.pop_items
        sorted_items = sorted(popularity_dict.items(), key=lambda x: x[1], reverse=True)
        sorted_items = [item[0] for item in sorted_items]  # 获取物品的名字

        # 每个组的大小
        group_size = len(sorted_items) // group_num

        # 将物品按流行度分为10组
        groups = [sorted_items[i * group_size: (i + 1) * group_size] for i in range(group_num)]
        with open(os.path.join(self.current_dir, 'group.json'), 'w') as f:
            json.dump(groups, f, indent=4)
        print('done for group')
        # 2. 计算set1和set2在每个group中的实际交互次数
        set1_interactions = []
        set2_interactions = []
        set3_interactions = []
        print('all', sum(test_dis.values()), sum(predict_dis.values()), sum(predict_pre_dis.values()))
        for idx, group in enumerate(groups):
            # 计算每个组的set1和set2的交互次数总和
            set1_group_interactions = sum(test_dis[item] for item in group if item in test_dis)
            set2_group_interactions = sum(predict_dis[item] for item in group if item in predict_dis)
            set3_group_interactions = sum(predict_dis[item] for item in group if item in predict_pre_dis)
            
            set1_interactions.append(set1_group_interactions)
            set2_interactions.append(set2_group_interactions)
            set3_interactions.append(set3_group_interactions)
            print(f'dong for group {idx}', set1_group_interactions, set2_group_interactions, set3_group_interactions)
        # print(sum(set1_group_interactions), sum(set2_group_interactions), sum(set3_group_interactions))
        # 3. 绘制结果图表
        group_labels = [f'Group {i+1}' for i in range(group_num)]

        x = np.arange(group_num)  # 10个组

        plt.figure(figsize=(10, 6))
        plt.bar(x - 0.2, set1_interactions, 0.2, label='Groundtruth Interactions', color='b')
        plt.bar(x, set2_interactions, 0.2, label='Cal Interactions', color='g')
        plt.bar(x + 0.2, set3_interactions, 0.2, label='Prediction Interactions', color='y')


        plt.xlabel('Popularity Group')
        plt.ylabel('Total Interactions')
        plt.title('Interactions in Each Popularity Group for Set1 and Set2')
        plt.xticks(x, group_labels)
        plt.legend()
        plt.yticks([])
        plt.tight_layout()
        plt.show()
        plt.savefig('./interactions_by_group.png')

    def draw_pop(self):
        interactions = np.array(list(self.pop_items.values()))

        # 计算累积概率分布
        sorted_interactions = np.sort(interactions)
        cdf = np.arange(1, len(interactions) + 1) / len(interactions)

        plt.figure(figsize=(10, 6))
        plt.plot(sorted_interactions, cdf, marker='.', linestyle='none')
        plt.xlabel('Interactions')
        plt.ylabel('CDF')
        plt.title('Cumulative Distribution Function of Item Interactions')
        plt.grid(True)
        plt.yticks([])  # 删除纵坐标的刻度
        plt.savefig('./pop_items.png')

    def draw_ind(self, test_data, rank, rank_pre, movie_new_id_dict):
        import random
        item_draw_num = 100
        popularity_dict = self.pop_items
        sorted_items = sorted(popularity_dict.items(), key=lambda x: x[1], reverse=True)
      
        top_10_items = [item[0] for item in sorted_items[:item_draw_num]] 
        # print(top_10_items)
        # #随机抽取
        # top_10_items = random.choices(sorted_items, k = item_draw_num)
        bottom_10_items = [item[0] for item in sorted_items[-item_draw_num:]]  # 流行度低的后十个item

        predict_dis = defaultdict(int)
        test_dis = defaultdict(int)
        predict_pre_dis = defaultdict(int)
        for i in range(len(test_data)):
            user_rank = rank[i]
            user_rec = user_rank.argsort()[:4]
            target_movie = test_data[i]['output'].strip("\"")
            target_movie_id = movie_new_id_dict[target_movie]
            test_dis[target_movie_id] += 4
            for rec in user_rec:
                predict_dis[rec.item()] += 1



            user_rank_pre = rank_pre[i]
            user_rec_pre = user_rank_pre.argsort()[:4]
            for rec in user_rec_pre:
                predict_pre_dis[rec.item()] += 1


        top_10_predict_freq = [predict_dis[item] for item in top_10_items]
        top_10_test_freq = [test_dis[item] for item in top_10_items]
        top_10_pre_freq = [predict_pre_dis[item] for item in top_10_items]
        print(top_10_predict_freq)
        print(top_10_test_freq)
        print(top_10_pre_freq)
        # bottom_10_predict_freq = [predict_dis[item] for item in bottom_10_items]
        # bottom_10_test_freq = [test_dis[item] for item in bottom_10_items]
        # bottom_10_pre_freq = [predict_pre_dis[item] for item in bottom_10_items]
        
      
        plt.figure(figsize=(10, 6))
        # x = np.arange(item_draw_num * 2)  # 10个组
        # plt.scatter(x, top_10_predict_freq + bottom_10_predict_freq, color='b', label=f'Top cal {item_draw_num} Items', s=100, alpha=0.7)
        # plt.scatter(x, top_10_test_freq + bottom_10_test_freq, color='g', label=f'Top groundtruth {item_draw_num} Items', s=100, alpha=0.7)
        # plt.scatter(x, top_10_pre_freq + bottom_10_pre_freq, color='r', label=f'Top predict {item_draw_num} Items', s=100, alpha=0.7)
        x = np.arange(item_draw_num )  # 10个组
        plt.scatter(x, top_10_predict_freq , color='b', label=f'Top cal {item_draw_num} Items', s=30, alpha=0.7)
        plt.scatter(x, top_10_test_freq , color='g', label=f'Top groundtruth {item_draw_num} Items', s=30, alpha=0.7)
        plt.scatter(x, top_10_pre_freq , color='r', label=f'Top predict {item_draw_num} Items', s=30, alpha=0.7)

        plt.xlabel('Predicted Frequency')
        plt.ylabel('Test Frequency')
        plt.title('Predicted vs Test Frequency for Popular and Unpopular Items')
        plt.legend()
        plt.tight_layout()
        plt.show()
        plt.savefig('./predict_vs_test_freq.png')

    def draw_test_dis(self, test_data, rank, rank_pre, movie_new_id_dict):
        test_dis = defaultdict(int)
        for i in range(len(test_data)):
            user_rank = rank[i]
            user_rec = user_rank.argsort()[:4]
            target_movie = test_data[i]['output'].strip("\"")
            target_movie_id = movie_new_id_dict[target_movie]
            test_dis[target_movie_id] += 1

        # 计算累积概率分布
        interactions = np.array(list(self.pop_items.values()))

        sorted_interactions = np.sort(interactions)
        sorted_interactions_train = [i / sum(sorted_interactions) for i in sorted_interactions]
        
        cdf = np.arange(1, len(interactions) + 1) / len(interactions)

        plt.figure(figsize=(10, 6))
        plt.plot(sorted_interactions, cdf, marker='.', linestyle='none')
        plt.xlabel('Interactions')
        plt.ylabel('CDF')
        plt.title('Cumulative Distribution Function of Item Interactions')
        plt.grid(True)
        plt.yticks([])  # 删除纵坐标的刻度
        plt.savefig('./pop_items.png')
       

        pass
class APLT_EVAL(Evaluation):
    def __init__(self, rank, test_dir, train_dir, item_path,
                    ):
        super().__init__(rank, test_dir, train_dir, item_path,
                    )
    
    def eval_user_metric(self, user_rec, cutoff):
        '''user_rec [itemid1, itemid2, itemid3]'''
        return len(set([i for i in user_rec[:cutoff].tolist()]) & self.long_items) / len(user_rec[:cutoff])



class ARP_EVAL(Evaluation):
    def __init__(self, rank, test_dir, train_dir, item_path,
                    ):
        super().__init__(rank, test_dir, train_dir, item_path,
                    )
    def eval_user_metric(self, user_rec, cutoff):
        # for i in user_rec[:cutoff].tolist():
        #     print(i)
        return sum([self.pop_items[i] for i in user_rec[:cutoff].tolist() if i in self.pop_items] ) / len(user_rec[:cutoff])




class DIS_EVAL(Evaluation):
    def __init__(self, rank, test_dir, train_dir, item_path,
                    ):
        super().__init__(rank, test_dir, train_dir, item_path,
                    )

        self.train_dis = np.array([float(v) / float(self.data_transaction) for k,v in self.pop_items.items()])



    def calculate_distribution_similarity(self, P, Q, epsilon=1e-10):
        P_smooth = P + epsilon
        Q_smooth = Q + epsilon   
        P_smooth /= P_smooth.sum()
        Q_smooth /= Q_smooth.sum()
        similarities = {}
        kl_result = np.sum(P_smooth * np.log(P_smooth / Q_smooth))
        similarities['KL Divergence'] = kl_result
        P_norm = P / norm(P)
        Q_norm = Q / norm(Q)
        cosine_result = np.dot(P_norm, Q_norm)
        similarities['Cosine Similarity'] = cosine_result
        
        M = 0.5 * (P_smooth + Q_smooth)
        js_result = 0.5 * (np.sum(P_smooth * np.log(P_smooth / M)) + np.sum(Q_smooth * np.log(Q_smooth / M)))
        similarities['Jensen-Shannon Divergence'] = js_result
        
        return [similarities['KL Divergence'], similarities['Cosine Similarity'], similarities['Jensen-Shannon Divergence']]

    def cal_training_testing(self, test_data, movie_dict):
        P = self.train_dis
        epsilon=1e-10

        predict_dis = defaultdict(int)
        for i in range(len(test_data)):
            
            try:
                rec = test_data[i]['output'][0].split('\"')[1]
                predict_dis[movie_dict[rec]] += 1
            except:
                pass

        total_predict = sum(predict_dis.values())
        predict_dis = np.array([float(predict_dis[k]) / float(total_predict) for k,v in self.pop_items.items()])

        Q = predict_dis
        P_smooth = P + epsilon
        Q_smooth = Q + epsilon   
        P_smooth /= P_smooth.sum()
        Q_smooth /= Q_smooth.sum()
        similarities = {}
        kl_result = np.sum(P_smooth * np.log(P_smooth / Q_smooth))
        similarities['KL Divergence'] = kl_result
        P_norm = P / norm(P)
        Q_norm = Q / norm(Q)
        cosine_result = np.dot(P_norm, Q_norm)
        similarities['Cosine Similarity'] = cosine_result
        
        M = 0.5 * (P_smooth + Q_smooth)
        js_result = 0.5 * (np.sum(P_smooth * np.log(P_smooth / M)) + np.sum(Q_smooth * np.log(Q_smooth / M)))
        similarities['Jensen-Shannon Divergence'] = js_result
        print(js_result)
          


    def get_predict_dis(self, test_data, rank, topk):
        predict_dis = defaultdict(int)
        for i in range(len(test_data)):
            user_rank = rank[i]
            user_rec = user_rank.argsort()[:topk]
            for rec in user_rec:
                predict_dis[rec.item()] += 1

        total_predict = sum(predict_dis.values())
        predict_dis = np.array([float(predict_dis[k]) / float(total_predict) for k,v in self.pop_items.items()])
        self.predict_dis = predict_dis


    def eval_metric(self):
        return self.calculate_distribution_similarity(self.train_dis, self.predict_dis)




