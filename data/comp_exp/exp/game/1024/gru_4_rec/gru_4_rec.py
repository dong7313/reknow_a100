#!/usr/bin/env python 
# -*- coding:utf-8 -*-
# Since - 2025/1/27
from recbole.quick_start import run_recbole


def main():
    run_recbole(model='GRU4Rec', config_file_list=['gru_4_rec.yaml'])


if __name__ == '__main__':
    main()
