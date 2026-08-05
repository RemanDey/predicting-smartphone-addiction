from xgboost import XGBRegressor
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
load_model = XGBRegressor()
load_model.load_model("xgboost_sklearn_model.json")
data_test=pd.read_csv('test.csv')
encoder=OrdinalEncoder()
encoded_columns=['gender','stress_level','academic_work_impact']
data_test[encoded_columns]=encoder.fit_transform(data_test[encoded_columns])
data_test.fillna(data_test.mean(), inplace=True)
y_pred = load_model.predict(data_test)
result = {
    "id": data_test['id'].tolist(),
    "addicted_label": y_pred.tolist()
}
pd.DataFrame(result).to_csv("submission.csv", index=False)