# Placeholder so the CI check exists before there are real tests. Importing
# the pinned dependencies at least confirms the CPU install worked.


def test_dependencies_import():
    import chess
    import numpy
    import torch
    import zstandard

    assert torch.tensor([1, 2]).sum().item() == 3
