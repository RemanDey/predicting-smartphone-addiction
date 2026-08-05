import numpy as np
import pandas as pd
from scipy.stats import uniform, randint
from sklearn.metrics import auc, accuracy_score, confusion_matrix, mean_squared_error, precision_score, recall_score, roc_auc_score, roc_curve  
from sklearn.model_selection import train_test_split, KFold,cross_val_score, GridSearchCV, RandomizedSearchCV
import xgboost as xgb
from sklearn.preprocessing import OrdinalEncoder

data_train = pd.read_csv('train.csv')
encoder=OrdinalEncoder()
encoded_columns=['gender','stress_level','academic_work_impact']
data_train[encoded_columns]=encoder.fit_transform(data_train[encoded_columns])
data_train.fillna(data_train.mean(), inplace=True)

x=data_train.drop(['addicted_label'], axis=1)
y=data_train['addicted_label']
xgb_model = xgb.XGBRegressor()
params={
    "colsample_bytree": uniform(0.7, 0.3),
    "gamma": uniform(0, 0.5),
    "learning_rate": 0.0001, # default 0.1 
    "max_depth": randint(10, 60), # default 3
    "n_estimators": randint(100, 150), # default 100
    "subsample": uniform(0.6, 0.4)
    
}
xgb_model.fit(x,y)
y_pred = xgb_model.predict(x)
xgb_model.save_model("xgboost_sklearn_model.json")
mse=roc_auc_score(y, y_pred)
print("roc:", np.sqrt(mse))