"""
Export PrDiMP50 model to ONNX format for deployment
"""

import argparse
import torch
import torch.onnx
import numpy as np
from prdimp.models.model_factory import build_model
from prdimp.utils.config import load_config
from prdimp.utils.checkpoint import load_checkpoint


def export_to_onnx(model, output_path, input_size=(255, 255), 
                   target_size=(127, 127), opset_version=11):
    """
    Export PrDiMP50 model to ONNX format
    
    Args:
        model: PrDiMP50 model
        output_path: Path to save ONNX model
        input_size: Size of search image (H, W)
        target_size: Size of target template (H, W)
        opset_version: ONNX opset version
    """
    model.eval()
    
    # Create dummy inputs
    search_image = torch.randn(1, 3, input_size[0], input_size[1])
    target_image = torch.randn(1, 3, target_size[0], target_size[1])
    
    # Export model
    # Note: ONNX export for PrDiMP50 is complex due to the online learning nature
    # We'll export the backbone and heads separately, or create a simplified version
    
    print(f"Exporting model to ONNX format...")
    print(f"Input size: {input_size}, Target size: {target_size}")
    
    try:
        # Export backbone separately (most commonly needed)
        backbone_output_path = output_path.replace('.onnx', '_backbone.onnx')
        print(f"\nExporting backbone to {backbone_output_path}...")
        
        torch.onnx.export(
            model.backbone,
            search_image,
            backbone_output_path,
            input_names=['search_image'],
            output_names=['layer2_features', 'layer3_features', 'layer4_features'],
            dynamic_axes={
                'search_image': {0: 'batch_size', 2: 'height', 3: 'width'},
                'layer2_features': {0: 'batch_size', 2: 'height', 3: 'width'},
                'layer3_features': {0: 'batch_size', 2: 'height', 3: 'width'},
                'layer4_features': {0: 'batch_size', 2: 'height', 3: 'width'}
            },
            opset_version=opset_version,
            verbose=False
        )
        print(f"✓ Backbone exported successfully")
        
        # For full model, we need to handle the forward pass differently
        # Create a wrapper that combines search and target features
        class PrDiMPWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
            
            def forward(self, search_image, target_features):
                # Assume target_features are pre-extracted
                search_features = self.model.backbone(search_image)
                search_feat = search_features['layer2']
                
                # Classification
                cls_scores = self.model.classification_head(
                    search_feat, target_features, None
                )
                
                # Regression
                bbox_mean, bbox_variance = self.model.regression_head(search_feat)
                
                return cls_scores, bbox_mean, bbox_variance
        
        wrapper_model = PrDiMPWrapper(model)
        target_features = torch.randn(1, 512, target_size[0] // 8, target_size[1] // 8)
        
        print(f"\nExporting full model (with pre-extracted target features) to {output_path}...")
        torch.onnx.export(
            wrapper_model,
            (search_image, target_features),
            output_path,
            input_names=['search_image', 'target_features'],
            output_names=['classification_scores', 'bbox_mean', 'bbox_variance'],
            dynamic_axes={
                'search_image': {0: 'batch_size', 2: 'height', 3: 'width'},
                'target_features': {0: 'batch_size', 2: 'height', 3: 'width'},
                'classification_scores': {0: 'batch_size', 2: 'height', 3: 'width'},
                'bbox_mean': {0: 'batch_size', 2: 'height', 3: 'width'},
                'bbox_variance': {0: 'batch_size', 2: 'height', 3: 'width'}
            },
            opset_version=opset_version,
            verbose=False
        )
        print(f"✓ Full model exported successfully")
        
        print(f"\n✓ ONNX export completed!")
        print(f"  - Backbone: {backbone_output_path}")
        print(f"  - Full model: {output_path}")
        print(f"\nNote: The full model expects pre-extracted target features.")
        print(f"      Extract target features using the backbone first.")
        
    except Exception as e:
        print(f"Error during ONNX export: {e}")
        print("Make sure you have onnx and onnxruntime installed:")
        print("  pip install onnx onnxruntime")
        raise


def verify_onnx_model(onnx_path):
    """
    Verify exported ONNX model
    
    Args:
        onnx_path: Path to ONNX model
    """
    try:
        import onnx
        import onnxruntime as ort
        
        # Load and check model
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print(f"✓ ONNX model verification passed: {onnx_path}")
        
        # Test inference
        print("\nTesting ONNX inference...")
        session = ort.InferenceSession(onnx_path)
        
        # Get input shapes
        input_shapes = {}
        for input_meta in session.get_inputs():
            input_shapes[input_meta.name] = input_meta.shape
        
        print(f"Input shapes: {input_shapes}")
        
        # Create dummy inputs
        inputs = {}
        for name, shape in input_shapes.items():
            # Replace dynamic dimensions with fixed values for testing
            shape = [1 if dim is None or dim == 'batch_size' else dim for dim in shape]
            inputs[name] = np.random.randn(*shape).astype(np.float32)
        
        # Run inference
        outputs = session.run(None, inputs)
        print(f"✓ Inference successful. Output shapes: {[out.shape for out in outputs]}")
        
    except ImportError:
        print("Warning: onnx or onnxruntime not installed. Skipping verification.")
        print("Install with: pip install onnx onnxruntime")
    except Exception as e:
        print(f"Warning: ONNX verification failed: {e}")


def main():
    parser = argparse.ArgumentParser(description='Export PrDiMP50 to ONNX')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='prdimp50.onnx', help='Output ONNX file path')
    parser.add_argument('--input-size', type=int, nargs=2, default=[255, 255], 
                       help='Input image size (H W)')
    parser.add_argument('--target-size', type=int, nargs=2, default=[127, 127],
                       help='Target template size (H W)')
    parser.add_argument('--opset', type=int, default=11, help='ONNX opset version')
    parser.add_argument('--verify', action='store_true', help='Verify exported model')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Build model
    print("Building model...")
    model = build_model(**config['model'])
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = load_checkpoint(args.checkpoint)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ Checkpoint loaded")
    
    # Export to ONNX
    export_to_onnx(
        model,
        args.output,
        input_size=tuple(args.input_size),
        target_size=tuple(args.target_size),
        opset_version=args.opset
    )
    
    # Verify if requested
    if args.verify:
        verify_onnx_model(args.output)


if __name__ == '__main__':
    main()


