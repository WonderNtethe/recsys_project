# scripts/train.py

import os
from recbole.quick_start import run_recbole
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='path to config yaml')
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='YooChoose')
    args = parser.parse_args()

    run_recbole(model=args.model, dataset=args.dataset, config_file_list=[args.config])

if __name__ == '__main__':
    main()
