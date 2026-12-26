    if val_loss < best_loss:
        best_loss, best_epoch = val_loss, epoch
        best_weights = deepcopy(model.state_dict())
    if epoch - best_epoch >= PATIENCE:
        break

model.load_state_dict(best_weights)
