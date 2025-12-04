"""
Test script for PrDiMP50
"""

import argparse
import torch
from prdimp.models.model_factory import build_model
from prdimp.utils.config import load_config
from prdimp.utils.checkpoint import load_checkpoint
from prdimp.evaluation.otb_eval import evaluate_otb
from prdimp.evaluation.got10k_eval import evaluate_got10k


def main():
    parser = argparse.ArgumentParser(description='Test PrDiMP50')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Load model
    model = build_model(**config['model'])
    checkpoint = load_checkpoint(config['model']['checkpoint'])
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    eval_config = config['evaluation']
    
    if eval_config['dataset'] == 'otb':
        results = evaluate_otb(
            config['model']['checkpoint'],
            eval_config['root_dir'],
            device=eval_config.get('device', 'cuda')
        )
        print(f"OTB Average AUC: {results['average_auc']:.4f}")
        print(f"OTB Average Precision@20: {results['average_precision_20']:.4f}")
    
    elif eval_config['dataset'] == 'got10k':
        results = evaluate_got10k(
            config['model']['checkpoint'],
            eval_config['root_dir'],
            device=eval_config.get('device', 'cuda')
        )
        print(f"GOT-10k Average IoU: {results['overall_average_iou']:.4f}")
    
    else:
        raise ValueError(f"Unknown dataset: {eval_config['dataset']}")


if __name__ == '__main__':
    main()

