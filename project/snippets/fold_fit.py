subset_x, subset_y = expression.loc[outer_train], responses.loc[outer_train]
xf, genes, params = build_shared_pool(subset_x, subset_y, inner_fit, local, "max_f", 2000)
x_attr = transform_heldout(expression, held, params)
