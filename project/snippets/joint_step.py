xb, yb = x_fit[idx], y_fit_t[idx]
opt.zero_grad(set_to_none=True)
yp, xr = joint(xb)
(loss_fn(yp, yb) + lambda_rec * loss_fn(xr, xb)).backward()
opt.step()
