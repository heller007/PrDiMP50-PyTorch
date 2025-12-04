"""
OTB evaluation
"""

import numpy as np
import cv2
from tqdm import tqdm
from prdimp.tracking.tracker import PrDiMPTracker
from prdimp.models.prdimp import PrDiMP50
from prdimp.evaluation.metrics import compute_success_plot, compute_precision_plot
from prdimp.datasets.otb import OTBDataset


def evaluate_otb(model_path, dataset_root, device='cuda'):
    """
    Evaluate on OTB dataset
    
    Args:
        model_path: Path to model checkpoint
        dataset_root: Root directory of OTB dataset
        device: Device for computation
    
    Returns:
        Dictionary with evaluation results
    """
    # Load model
    model = PrDiMP50()
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create tracker
    tracker = PrDiMPTracker(model, device=device)
    
    # Load dataset
    dataset = OTBDataset(dataset_root)
    
    all_results = {}
    
    for seq_idx in tqdm(range(len(dataset)), desc="Evaluating OTB"):
        seq = dataset.get_sequence(seq_idx)
        seq_name = seq['name']
        
        # Track sequence
        predicted_bboxes = []
        
        for frame_idx, img_file in enumerate(seq['images']):
            img_path = os.path.join(seq['image_dir'], img_file)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
            
            if frame_idx == 0:
                # Initialize
                initial_bbox = seq['groundtruth'][0]
                tracker.initialize(image, initial_bbox)
                predicted_bboxes.append(initial_bbox)
            else:
                # Track
                bbox, confidence = tracker.track(image)
                predicted_bboxes.append(bbox)
        
        # Evaluate
        gt_bboxes = seq['groundtruth'][:len(predicted_bboxes)]
        
        # Success plot
        success_rates, auc = compute_success_plot(predicted_bboxes, gt_bboxes)
        
        # Precision plot
        precision_rates, prec_20 = compute_precision_plot(predicted_bboxes, gt_bboxes)
        
        all_results[seq_name] = {
            'success_auc': auc,
            'precision_20': prec_20,
            'success_rates': success_rates,
            'precision_rates': precision_rates
        }
    
    # Average results
    avg_auc = np.mean([r['success_auc'] for r in all_results.values()])
    avg_prec_20 = np.mean([r['precision_20'] for r in all_results.values()])
    
    return {
        'average_auc': avg_auc,
        'average_precision_20': avg_prec_20,
        'per_sequence': all_results
    }

