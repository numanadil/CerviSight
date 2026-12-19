from torch.optim.lr_scheduler import ReduceLROnPlateau


def build_scheduler(
    optimizer,
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    **kwargs
):
    """
    Reduce learning rate when validation loss plateaus.
    """

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=factor,
        patience=patience,
        min_lr=min_lr
    )

    return scheduler