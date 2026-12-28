import sys

if sys.platform == 'darwin':
    # PyTorch 2.16 crashes on Apple Silicon when running LSTMs with batch size 1 ("could not create a primitive").
    # Disable oneDNN (MKL-DNN) as workaround until it's fixed: https://github.com/pytorch/pytorch/issues/210121
    # Done here such that it also applies to all RLlib workers, which import deepcomp in separate processes.
    import torch

    torch.backends.mkldnn.enabled = False
