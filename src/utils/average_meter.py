class AverageMeter:
    """
    Computes and stores the average value.
    """

    def __init__(self):

        self.reset()

    def reset(self):

        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value, n=1):

        self.val = value

        self.sum += value * n

        self.count += n

        self.avg = self.sum / self.count