# Resultados preliminares - Modelagem

Validacao local: holdout com 20% do treino, random_state=42.
Outliers removidos apenas do treino: 2 linhas com GrLivArea > 4000 e SalePrice < 300000.

| Modelo | Tempo treino (s) | RMSLE | RMSE ($) | MAE ($) | R2 |
|---|---:|---:|---:|---:|---:|
| Ridge | 0.10 | 0.11268 | 20509.28 | 13881.18 | 0.93444 |
| Gradient Boosting | 6.60 | 0.12145 | 22035.03 | 14505.57 | 0.92433 |
| Random Forest | 7.69 | 0.13277 | 26962.65 | 16838.51 | 0.88670 |

Modelo salvo para submissao: **Ridge** (`modelo_final.joblib`).
RMSLE medio em validacao cruzada 5-fold: **0.11238** (desvio: 0.00411).

O pipeline final usa imputacao por mediana para variaveis numericas, imputacao com 'Nenhum' para categoricas, OneHotEncoder com handle_unknown='ignore' e transformacao log1p/expm1 no alvo via TransformedTargetRegressor. A remocao de outliers foi aplicada somente no treinamento; dados de teste nao sao filtrados. No pos-processamento, as previsoes sao limitadas entre 0 e 745000, que e o maior preco observado no treino.
