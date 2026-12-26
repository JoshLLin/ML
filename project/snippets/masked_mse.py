def masked_mse_loss(pred, target, mask):
    count = mask.sum(dim=0)
    task_mse = (((pred - target)**2) * mask).sum(dim=0) / count.clamp_min(1)
    return task_mse.sum() / (count > 0).sum().clamp_min(1)
