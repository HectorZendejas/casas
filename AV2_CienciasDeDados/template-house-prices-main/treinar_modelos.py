import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_squared_log_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42


def remover_outliers_treino(df):
    mascara_outlier = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000)
    return df.loc[~mascara_outlier].copy(), int(mascara_outlier.sum())


def calcular_metricas(y_true, y_pred):
    y_pred = np.clip(y_pred, a_min=0, a_max=None)
    return {
        "RMSLE": float(np.sqrt(mean_squared_log_error(y_true, y_pred))),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def montar_preprocessador(X):
    colunas_numericas = X.select_dtypes(include=[np.number]).columns.tolist()
    colunas_categoricas = X.select_dtypes(exclude=[np.number]).columns.tolist()

    pipe_numerico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    pipe_categorico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Nenhum")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", pipe_numerico, colunas_numericas),
            ("cat", pipe_categorico, colunas_categoricas),
        ],
        remainder="drop",
    )


def montar_modelo(X, estimador):
    return TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("preprocessamento", montar_preprocessador(X)),
                ("modelo", estimador),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def main():
    treino = pd.read_csv("../treino.csv")
    treino_modelo, qtd_outliers = remover_outliers_treino(treino)

    X = treino_modelo.drop(columns=["SalePrice", "Id"])
    y = treino_modelo["SalePrice"]

    X_treino, X_valid, y_treino, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    candidatos = {
        "Ridge": Ridge(alpha=20.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.85,
            random_state=RANDOM_STATE,
        ),
    }

    resultados = []

    for nome, estimador in candidatos.items():
        inicio = time.perf_counter()
        modelo = montar_modelo(X_treino, estimador)
        modelo.fit(X_treino, y_treino)
        tempo = time.perf_counter() - inicio

        pred = modelo.predict(X_valid)
        metricas = calcular_metricas(y_valid, pred)
        resultados.append({"Modelo": nome, "Tempo treino (s)": tempo, **metricas})

    tabela = pd.DataFrame(resultados).sort_values("RMSLE")
    melhor_nome = tabela.iloc[0]["Modelo"]

    modelo_final = montar_modelo(X, candidatos[melhor_nome])
    modelo_final.fit(X, y)
    joblib.dump(modelo_final, "modelo_final.joblib")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores_cv = -cross_val_score(
        montar_modelo(X, candidatos[melhor_nome]),
        X,
        y,
        scoring="neg_root_mean_squared_log_error",
        cv=cv,
        n_jobs=1,
    )

    linhas = [
        "# Resultados preliminares - Modelagem",
        "",
        "Validacao local: holdout com 20% do treino, random_state=42.",
        f"Outliers removidos apenas do treino: {qtd_outliers} "
        "linhas com GrLivArea > 4000 e SalePrice < 300000.",
        "",
        "| Modelo | Tempo treino (s) | RMSLE | RMSE ($) | MAE ($) | R2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, linha in tabela.iterrows():
        linhas.append(
            f"| {linha['Modelo']} | {linha['Tempo treino (s)']:.2f} | "
            f"{linha['RMSLE']:.5f} | {linha['RMSE']:.2f} | "
            f"{linha['MAE']:.2f} | {linha['R2']:.5f} |"
        )

    linhas.extend(
        [
            "",
            f"Modelo salvo para submissao: **{melhor_nome}** (`modelo_final.joblib`).",
            f"RMSLE medio em validacao cruzada 5-fold: **{scores_cv.mean():.5f}** "
            f"(desvio: {scores_cv.std():.5f}).",
            "",
            "O pipeline final usa imputacao por mediana para variaveis numericas, "
            "imputacao com 'Nenhum' para categoricas, OneHotEncoder com "
            "handle_unknown='ignore' e transformacao log1p/expm1 no alvo via "
            "TransformedTargetRegressor. A remocao de outliers foi aplicada somente "
            "no treinamento; dados de teste nao sao filtrados.",
        ]
    )
    with open("resultados_modelagem.md", "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(linhas) + "\n")

    print(tabela.to_string(index=False))
    print(f"\nOutliers removidos do treino: {qtd_outliers}")
    print(f"\nModelo final salvo: {melhor_nome}")
    print(f"RMSLE CV 5-fold: {scores_cv.mean():.5f} +/- {scores_cv.std():.5f}")


if __name__ == "__main__":
    main()
