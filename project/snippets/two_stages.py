reconstruction = train_stage(
    ae, x_fit, x_fit, x_val, x_val, OUT / f"{drug}_AE.pt"
)
predictor = make_predictor(deepcopy(ae.encoder))
prediction = train_stage(
    predictor, x_fit, tensor(y_fit[:, None]), x_val, tensor(y_val[:, None]),
    OUT / f"{drug}_AE-MLP.pt"
)
