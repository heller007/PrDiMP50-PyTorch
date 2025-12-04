"""
Model factory for creating PrDiMP50 models
"""

from prdimp.models.prdimp import PrDiMP50


def build_model(model_name='prdimp50', **kwargs):
    """
    Build a model by name
    
    Args:
        model_name: Name of the model ('prdimp50')
        **kwargs: Additional arguments for model initialization
    
    Returns:
        Model instance
    """
    if model_name.lower() == 'prdimp50':
        return PrDiMP50(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")

