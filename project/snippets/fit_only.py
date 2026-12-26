ids = splits[drug]["fit"]
x = expression.loc[ids]
y = labels.loc[ids, drug].to_numpy()
retained = x.columns[x.isna().mean() <= 0.20]
imputer = SimpleImputer(strategy="median")
filled = imputer.fit_transform(x[retained])
variance = VarianceThreshold(threshold=0)
clean = variance.fit_transform(filled)
