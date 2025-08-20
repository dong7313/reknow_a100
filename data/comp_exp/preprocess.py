#!/usr/bin/env python 
# -*- coding:utf-8 -*-
# Since - 2025/1/26
import os.path

import pandas as pd


def get_atom_files_game_1024():
    path_pair_s = [
        ("data/game/raw/train_10240.json", "data/game/1024/game/game.train.inter",),
        ("data/game/raw/test_5000.json", "data/game/1024/game/game.test.inter",),
        ("data/game/raw/valid_5000.json", "data/game/1024/game/game.valid.inter",)
    ]
    get_atom_files(path_pair_s, "game")


def get_atom_files_movie_1024():
    path_pair_s = [
        ("data/movie/raw/train_10240.json", "data/movie/1024/movie/movie.train.inter",),
        ("data/movie/raw/test_5000.json", "data/movie/1024/movie/movie.test.inter",),
        ("data/movie/raw/valid_5000.json", "data/movie/1024/movie/movie.valid.inter",)
    ]
    get_atom_files(path_pair_s, "movie")


def get_atom_files_game_full():
    path_pair_s = [
        ("data/game/raw/train.json", "data/game/full/game/game.train.inter",),
        ("data/game/raw/test_5000.json", "data/game/full/game/game.test.inter",),
        ("data/game/raw/valid_5000.json", "data/game/full/game/game.valid.inter",)
    ]
    get_atom_files(path_pair_s, "game")


def get_atom_files(path_pair_s, data="game"):
    if data == "game":
        df_to_atom = df_to_atom_game
    elif data == "movie":
        df_to_atom = df_to_atom_movie
    else:
        raise ValueError("unknown data type")

    for pair in path_pair_s:
        if not os.path.exists(os.path.dirname(pair[1])):
            os.makedirs(os.path.dirname(pair[1]))
        df_to_atom(pair[0]).to_csv(pair[1], index=False, sep="\t")


def df_to_atom_game(path):
    df = pd.read_json(path)
    columns_to_keep = ["user_id", "history_item_id", "item_id", "rating", "timestamp"]
    df = df.loc[:, columns_to_keep]
    list_column = "history_item_id"
    df.loc[:, list_column] = df.loc[:, list_column].apply(lambda x: " ".join(str(each) for each in eval(x)))
    df = df.rename({
        "user_id": "user_id:token",
        "history_item_id": "item_id_list:token_seq",  # TODO 这里直接改名了，不确定下游是怎么生效的
        "item_id": "item_id:token",
        "rating": "rating:float",
        "timestamp": "timestamp:token"  # timestamp 应该没有用到
    },
        axis=1)
    return df


def df_to_atom_movie(path):
    df = pd.read_json(path)
    columns_to_keep = ["user_id", "history_movie_id", "movie_id", "rating", "timestamp"]
    df = df.loc[:, columns_to_keep]
    list_column = "history_movie_id"
    df.loc[:, list_column] = df.loc[:, list_column].apply(lambda x: " ".join(str(each) for each in eval(x)))
    df = df.rename({
        "user_id": "user_id:token",
        "history_movie_id": "item_id_list:token_seq",  # TODO 这里直接改名了，不确定下游是怎么生效的
        "movie_id": "item_id:token",
        "rating": "rating:float",
        "timestamp": "timestamp:token"  # timestamp 应该没有用到
    },
        axis=1)
    return df


if __name__ == '__main__':
    get_atom_files_movie_1024()
