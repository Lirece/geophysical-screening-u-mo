import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def predict_u(development,held):
    columns=['DEN','MS','GR','RES','Vp']
    a=development[columns];b=held[columns]
    med=a.median()
    scale=StandardScaler().fit(a.fillna(med))
    x=scale.transform(a.fillna(med))
    forest=RandomForestRegressor(n_estimators=80,max_depth=5,min_samples_leaf=3,random_state=42,n_jobs=1)
    forest.fit(x,np.log1p(development.U))
    return np.expm1(forest.predict(scale.transform(b.fillna(med))))
