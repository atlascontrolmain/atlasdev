# Para hacer pruebas de la busqueda de hiperparámetros
from pathlib import Path
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import expon, loguniform
from sklearn.feature_selection import SelectFromModel
import pandas as pd
import tarfile
import urllib.request
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.cluster import KMeans
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
from sklearn.experimental import enable_halving_search_cv  # noqa
from sklearn.model_selection import HalvingRandomSearchCV
from sklearn.svm import LinearSVR
from sklearn.svm import SVR
from sklearn.feature_selection import SelectFromModel

"""B. Preprocesamiento (copiar de tu cap02_14)

[ ] ClusterSimilarity, column_ratio, ratio_name, ratio_pipeline
[ ] log_pipeline, cat_pipeline, default_num_pipeline
[ ] ColumnTransformer → preprocessing

C. Modelo SVR

[ ] Pipeline: preprocessing + SVR()
[ ] param_grid con 2 diccionarios: linear (varios C) y rbf (varios C y gamma)
[ ] GridSearchCV con cv=3 y scoring="neg_root_mean_squared_error"
[ ] fit con las 5,000 filas ✅ checkpoint (puede tardar)

D. Resultados

[ ] Imprimir best_params_
[ ] Imprimir el mejor RMSE (-best_score_)
[ ] Comparar contra el RMSE de tu RandomForest: ¿gana o pierde el SVR?"""

DATA_DIR = Path(__file__).resolve().parents[3] / "datasets"   # atlas_lab/datasets

def load_housing_data():
    tarball_path = DATA_DIR / "housing.tgz"
    if not tarball_path.is_file():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path=DATA_DIR)
    return pd.read_csv(DATA_DIR / "housing/housing.csv")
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




selector_pipeline = Pipeline([
    ('preprocessing', preprocessing),
    ('selector', SelectFromModel(RandomForestRegressor(random_state=42),
                                 threshold=0.005))
])

"""El error es de orden. En la línea 140 usas rnd_search.best_params_, pero rnd_search se 
crea hasta la línea 145. 
Python lee de arriba hacia abajo, y cuando llega a la 140 ese nombre todavía no existe.

La idea del libro es esta: usar los mejores
hiperparámetros que ya encontraste en el ejercicio 2 y 
solo medir si quitar features ayuda. Como aquí ya no buscas nada, 
no necesitas un RandomizedSearchCV, te basta con cross_val_score.
"""
""",  # min feature importance
    ('svr', SVR(C=rnd_search.best_params_["svr__C"],
                gamma=rnd_search.best_params_["svr__gamma"],
                kernel=rnd_search.best_params_["svr__kernel"])),"""

rnd_search = RandomizedSearchCV(selector_pipeline, cv=3,
                           scoring="neg_root_mean_squared_error",
                           n_jobs=-1, verbose=1,random_state=42)
rnd_search.fit(housing.iloc[:1000], housing_labels.iloc[:1000])

print(rnd_search.best_params_)
print(-rnd_search.best_score_)   # mejor RMSE
