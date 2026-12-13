"""Estos no son los métodos ensemble xd

Analyze the Best Models and Their Errors

sklearn.feature_selection.SelectFromModel feature_importances_ y selecciona las características más útiles. Luego, cuando
llamas a transform(), elimina las otras características."""

from pathlib import Path
import pandas as pd
import tarfile
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.model_selection import train_test_split
from pandas.plotting import scatter_matrix # otra forma de obtener coef. co. (r)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.cluster import KMeans
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
from sklearn.experimental import enable_halving_search_cv  # noqa
from sklearn.model_selection import HalvingRandomSearchCV
from sklearn.feature_selection import SelectFromModel

def load_housing_data():
        tarball_path = Path("datasets/housing.tgz")
        if not tarball_path.is_file():
            Path("datasets").mkdir(parents=True, exist_ok=True)
            url = "https://github.com/ageron/data/raw/main/housing.tgz"
            urllib.request.urlretrieve(url, tarball_path)
            with tarfile.open(tarball_path) as housing_tarball:
                housing_tarball.extractall(path="datasets")
        return pd.read_csv(Path("datasets/housing/housing.csv"))
housing = load_housing_data()

housing['income_cat'] = pd.cut(housing['median_income'],bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                               labels=[1,2,3,4,5])

strat_train_set, strat_test_set = train_test_split(
    housing, test_size=0.2, stratify=housing["income_cat"], random_state=42)

for set_ in (strat_train_set, strat_test_set):
    set_.drop("income_cat", axis=1, inplace=True)

housing=strat_train_set.drop('median_house_value',axis=1)
housing_labels=strat_train_set['median_house_value'].copy()

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_clusters, n_init=10,
                              random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self  # always return self!

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)
    
    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

# Sustito de toda la parte manual
def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]  # feature names out

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
        StandardScaler())

log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log, feature_names_out="one-to-one"),
    StandardScaler())

cluster_simil = ClusterSimilarity(n_clusters=10, gamma=1., random_state=42)

cat_pipeline = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore"))

default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                     StandardScaler())
preprocessing = ColumnTransformer([
        ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
        ("people_per_house", ratio_pipeline(), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                               "households", "median_income"]),
        ("geo", cluster_simil, ["latitude", "longitude"]),
        ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
    ],
    remainder=default_num_pipeline)  # one column remaining: housing_median_age
housing_prepared = preprocessing.fit_transform(housing)

# from sklearn.ensemble import RandomForestRegressor
full_pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("random_forest", RandomForestRegressor(random_state=42)),
])

# hipotesis eliminando la features
full_pipeline_select = Pipeline([
    ("preprocessing", preprocessing),
    ("selector", SelectFromModel(RandomForestRegressor(random_state=42))),
    ("random_forest", RandomForestRegressor(random_state=42)),
])
param_distribs = {"preprocessing__geo__n_clusters": randint(3, 51),
                    "random_forest__max_features": randint(2, 11)}

rnd_search = HalvingRandomSearchCV(full_pipeline, param_distributions=param_distribs,
                                     resource='random_forest__n_estimators',
                                     n_candidates=9, min_resources='exhaust', max_resources=90, cv=3,
                                     random_state=42, n_jobs=-1, scoring='neg_root_mean_squared_error', 
                                     verbose=1)

rnd_search_select = HalvingRandomSearchCV(full_pipeline_select, param_distributions=param_distribs,
                                     resource='random_forest__n_estimators',
                                     n_candidates=9, min_resources='exhaust', max_resources=90, cv=3,
                                     random_state=42, n_jobs=-1, scoring='neg_root_mean_squared_error', 
                                     verbose=1)
"""rnd_search.fit(housing, housing_labels)"""

rnd_search_select.fit(housing.iloc[:2000], housing_labels.iloc[:2000])
rnd_search.fit(housing.iloc[:2000], housing_labels.iloc[:2000])
print('Mejor score RMSE val.cruz.',-rnd_search.best_score_)
print('Mejor score RMSE val.cruz. con SelectFromModel',-rnd_search_select.best_score_)


"""print(rnd_search.n_candidates_, rnd_search.n_resources_)"""
"""print(rnd_search.best_params_)
print(-rnd_search.best_score_)   # mejor RMSE
print(rnd_search.best_estimator_) # aquí se guarda el modelo chingón ya ajustado con los 
# nuevos parametros que encontró random search"""

cv_res = pd.DataFrame(rnd_search.cv_results_)
cv_res.sort_values(by="mean_test_score", ascending=False, inplace=True)
cv_res = cv_res[["param_preprocessing__geo__n_clusters",
                 "param_random_forest__max_features", "split0_test_score",
                 "split1_test_score", "split2_test_score", "mean_test_score"]]
score_cols = ["split0", "split1", "split2", "mean_test_rmse"]
cv_res.columns = ["n_clusters", "max_features"] + score_cols
cv_res[score_cols] = -cv_res[score_cols].round().astype(np.int64)
print(cv_res.head())

cv_res_select = pd.DataFrame(rnd_search_select.cv_results_)
cv_res_select.sort_values(by="mean_test_score", ascending=False, inplace=True)
cv_res_select = cv_res_select[["param_preprocessing__geo__n_clusters",
                 "param_random_forest__max_features", "split0_test_score",
                 "split1_test_score", "split2_test_score", "mean_test_score"]]
score_cols_select = ["split0", "split1", "split2", "mean_test_rmse"]
cv_res_select.columns = ["n_clusters", "max_features"] + score_cols_select
cv_res_select[score_cols_select] = -cv_res_select[score_cols_select].round().astype(np.int64)
print(cv_res_select.head())

"""importancia relativa de cada atributo para hacer predicciones
precisas"""

final_model = rnd_search.best_estimator_  # includes preprocessing
feature_importances = final_model["random_forest"].feature_importances_
print(feature_importances.round(2))
"""print(sorted(zip(feature_importances,
           final_model["preprocessing"].get_feature_names_out()),
           reverse=True))"""
feature_importances_df = pd.DataFrame(sorted(zip(feature_importances,
           final_model["preprocessing"].get_feature_names_out()),
           reverse=True), columns=['x','y'])
print(feature_importances_df.head())

final_model_select = rnd_search_select.best_estimator_  # includes preprocessing
feature_importances_select = final_model_select["random_forest"].feature_importances_
print(feature_importances_select.round(2))
"""print(sorted(zip(feature_importances,
           final_model["preprocessing"].get_feature_names_out()),
           reverse=True))"""
feature_importances_df_select = pd.DataFrame(sorted(zip(feature_importances_select,
           final_model_select[:-1].get_feature_names_out()),
           reverse=True), columns=['x','y'])
print(feature_importances_df_select.head())
