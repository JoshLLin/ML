"""Check bootstrap invariances using known identical/perfect predictions."""
from pathlib import Path
import json
import tempfile
import numpy as np
import pandas as pd
import analyze

analyze.B=128
rows=[]
for d in analyze.DRUGS:
    for i in range(12):
        y=float(i)/10
        for model,seeds in [('FS-Ridge',[-1]),('ElasticNet',[-1]),('TwinNN',[11,23]),
                            ('TwinNN ensemble',[-2]),('Perfect',[-1])]:
            for seed in seeds:
                rows.append(dict(DRUG_ID=d,model_id=f'cell{i:02d}',Model=model,seed=seed,y=y,
                                 pred=y if model=='Perfect' else y+.1))
frame=pd.DataFrame(rows)
checks=[]
with tempfile.TemporaryDirectory() as path:
    directory=Path(path)
    for repeated in [False,True]:
        f=pd.concat([frame.assign(repeat=r) for r in [1,2]]) if repeated else frame
        ci=analyze.paired_intervals(f,directory,repeat=repeated)
        twins=ci[ci.Model.str.startswith('TwinNN')]
        perfect=ci[ci.Model=='Perfect']
        checks.append(dict(repeated=repeated,identical_predictions_zero=bool(
            abs(twins[['delta_RMSE','lower_95','upper_95']].to_numpy()).max()<1e-10),
            perfect_prediction_known_delta=bool(np.allclose(perfect.delta_RMSE,-.1))))
assert all(c['identical_predictions_zero'] and c['perfect_prediction_known_delta'] for c in checks)
target=Path(__file__).resolve().parent/'results/bootstrap_selfcheck.json'
target.write_text(json.dumps(checks,indent=2))
print('Bootstrap invariance checks passed: fixed and repeated evaluations')
