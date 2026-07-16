def test_imports():
    import dolfinx
    import pymor
    import torch
    import sklearn

    assert dolfinx.__version__
    assert pymor.__version__
    assert torch.__version__
    assert sklearn.__version__
