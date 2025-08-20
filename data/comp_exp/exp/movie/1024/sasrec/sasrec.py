#!/usr/bin/env python 
# -*- coding:utf-8 -*-
# Since - 2025/1/27
from recbole.quick_start import run_recbole


def main():
    run_recbole(model='SASRec', config_file_list=['sasrec.yaml'])


if __name__ == '__main__':
    main()
