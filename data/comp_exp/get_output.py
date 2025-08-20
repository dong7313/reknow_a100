#!/usr/bin/env python 
# -*- coding:utf-8 -*-
# Since - 2025/2/5
import os
from glob import glob

import pandas as pd
from recbole.quick_start.quick_start import load_data_and_model
from recbole.utils.case_study import full_sort_topk


def get_output():
    pth_file_path = sorted(glob("./**/*.pth", recursive=True), reverse=True)[0]
    print('****************', pth_file_path)
    config, model, dataset, train_data, valid_data, test_data = load_data_and_model(pth_file_path)
    uid_series = dataset.token2id(dataset.uid_field, list(dataset.field2token_id["user_id"].keys()))

    # 获取测试集的 predict 结果
    top_k_score, top_k_iid_list = full_sort_topk(uid_series, model, test_data, k=10, device=config['device'])
    external_predict_item_list = dataset.id2token(dataset.iid_field, top_k_iid_list.cpu())  # external tokens of top 10 items
    predict_series = pd.Series([list(row) for row in external_predict_item_list], name="item_id_list")

    # 获取测试集原始数据
    print(test_data.__iter__())
    test_data_: tuple = next(test_data.__iter__())
    test_data_item_id_list = test_data_[0].item_id_list
    external_test_data_item_id_list = dataset.id2token(dataset.iid_field, test_data_item_id_list.cpu())
    test_id_list_series = pd.Series([list(row) for row in external_test_data_item_id_list], name="predict_id_list")
    test_data_item_id = test_data_[0].item_id
    external_test_data_item_id = dataset.id2token(dataset.iid_field, test_data_item_id.cpu())
    test_id_series = pd.Series(external_test_data_item_id, name="item_id")

    output_df = pd.concat([test_id_list_series, test_id_series, predict_series], axis=1)
    output_df.to_json("test_5000_with_predict.json")


def get_only_one_pth_path_s() -> list:
    pth_path_s = glob("./**/*.pth", recursive=True)
    pth_path_s = sorted(pth_path_s, reverse=True)
    filtered_dataset_size_model = set()
    filtered_pth_paths = []
    for path in pth_path_s:
        path_split = path.split(os.path.sep)
        dataset_size_model = path_split[-5] + path_split[-4] + path_split[-3]
        if dataset_size_model in filtered_dataset_size_model:
            continue
        else:
            filtered_dataset_size_model.add(dataset_size_model)
            filtered_pth_paths.append(path)
    return filtered_pth_paths


def main():
    cur_dir = os.getcwd()
    filtered_pth_paths = get_only_one_pth_path_s()
    print(filtered_pth_paths)
    for filtered_pth_path in filtered_pth_paths:
        if 'SASRec' not in filtered_pth_path:
            continue
        print('-----------', filtered_pth_path)
        model_path = os.path.normpath(os.path.join(filtered_pth_path, "../.."))
        os.chdir(model_path)
        print(model_path)
        get_output()
        os.chdir(cur_dir)


if __name__ == '__main__':
    main()
