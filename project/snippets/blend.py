order = ['ElasticNet', 'SparseENet', 'TissueENet', 'DualRidge']
Z = np.column_stack([oof[json.dumps(choices[m], sort_keys=True)] for m in order])
target = y.loc[tr, drug].to_numpy(dtype=float)
prior = np.array([.5, .2, .1, .2])
opt = minimize(
    lambda w: np.mean((target - Z @ w)**2) / np.var(target)
              + .05 * np.sum((w - prior)**2),
    prior, method='SLSQP', bounds=[(0., 1.)] * 4,
    constraints=[dict(type='eq', fun=lambda w: w.sum() - 1)],
    options=dict(ftol=1e-10, maxiter=500))
assert opt.success
choices['StackedBlend'] = dict(models=order, weights=opt.x.tolist())
