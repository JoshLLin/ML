outer_tr = all_cids[tr_i]
outer_te = all_cids[te_i]
inner_gkf = GroupKFold(n_splits=5)
in_fit_i, in_val_i = next(inner_gkf.split(outer_tr, groups=full_cell.loc[outer_tr, "cancer_type"]))
f_fit, f_val = outer_tr[in_fit_i], outer_tr[in_val_i]
