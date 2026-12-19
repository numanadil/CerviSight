import torch.optim as optim


def build_optimizer(
    model,
    lr=1e-3,
    weight_decay=1e-4
):
    """
    Builds optimizer for trainable parameters only.
    """

    optimizer = optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),

        lr=lr,
        weight_decay=weight_decay
    )

    return optimizer