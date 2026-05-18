# Roteiro - Modelagem preliminar

## Objetivo

Nesta etapa, a equipe evoluiu do diagnostico inicial para uma primeira estrutura funcional de modelagem. O foco foi deixar o `pipeline.py` rodando automaticamente e comparar os primeiros modelos usando uma validacao local.

## Estrutura do pipeline

- O arquivo `pipeline.py` manteve a funcao obrigatoria `prever_precos(caminho_arquivo_teste)`.
- O modelo salvo fica em `modelo_final.joblib`.
- O script le qualquer CSV de teste no mesmo formato da base original e retorna apenas um `np.array` com os precos previstos.
- O pre-processamento fica dentro do objeto salvo, evitando diferenca entre treino e teste.

## Pre-processamento usado

- Remocao de `Id` no treinamento, pois e apenas identificador.
- Remocao de 2 outliers extremos apenas da base de treino: `GrLivArea > 4000` e `SalePrice < 300000`.
- Imputacao das variaveis numericas pela mediana.
- Imputacao das variaveis categoricas com `Nenhum`, preservando a ideia de ausencia de garagem, piscina, porao, cerca etc.
- Codificacao das categoricas com `OneHotEncoder(handle_unknown="ignore")`, para nao quebrar caso o teste tenha categorias novas.
- Transformacao do alvo com `log1p(SalePrice)` e retorno automatico para dolares com `expm1`, usando `TransformedTargetRegressor`.
- Pos-processamento das previsoes entre 0 e 745000, evitando valores negativos ou extrapolacoes acima do maior preco observado no treino.

## Modelos preliminares

Foram testados tres modelos iniciais:

- `Ridge`: baseline linear regularizado.
- `Random Forest`: ensemble baseado em arvores.
- `Gradient Boosting`: ensemble sequencial de arvores.

Com a remocao dos outliers definidos na analise inicial, o melhor resultado preliminar passou a ser do `Ridge`, com menor RMSLE local e menor RMSLE medio em validacao cruzada.

As metricas consolidadas estao no arquivo `resultados_modelagem.md`.

## Proximos passos

- Testar ajustes de hiperparametros do melhor modelo.
- Avaliar novas variaveis, como area total, idade do imovel e indicadores de qualidade.
- Comparar com modelos mais fortes, caso permitido pelas dependencias, como XGBoost ou HistGradientBoosting.
- Atualizar o relatorio tecnico com a tabela final de RMSLE, RMSE, MAE, R2 e tempo de treino.
