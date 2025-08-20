#!/usr/bin/env python 
# -*- coding:utf-8 -*-
# Since - 2025/1/27
from recbole.quick_start import run_recbole


def main():
    run_recbole(model='BERT4Rec', config_file_list=['bert_4_rec.yaml'])


if __name__ == '__main__':
    main()
