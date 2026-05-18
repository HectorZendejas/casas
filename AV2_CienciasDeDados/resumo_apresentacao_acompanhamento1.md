# Roteiro — Acompanhamento 1

## Objetivo

Neste acompanhamento, o foco foi entender a base House Prices e definir uma estratégia de limpeza antes da modelagem. A base de treino tem 1.168 imóveis, 79 variáveis explicativas e a variável alvo `SalePrice`. A base de teste público tem 1.459 imóveis e não possui `SalePrice`.

## Principais descobertas da EDA

- A variável alvo `SalePrice` é assimétrica à direita: existem poucos imóveis muito caros que puxam a média para cima.
- A mediana do preço é aproximadamente US$ 165 mil, enquanto a média é aproximadamente US$ 181 mil.
- A transformação `log1p(SalePrice)` deixa a distribuição mais equilibrada, o que combina com a métrica RMSLE usada na competição.
- As variáveis numéricas mais correlacionadas com o preço são `OverallQual`, `GrLivArea`, `GarageCars`, `GarageArea`, `TotalBsmtSF`, `1stFlrSF`, `FullBath`, `YearBuilt` e `YearRemodAdd`.
- A variável `Neighborhood` também é importante, porque os bairros apresentam medianas de preço bem diferentes.

## Diagnóstico de nulos

Muitos nulos não são erro de preenchimento. Pelo dicionário de dados, eles representam ausência de uma característica:

- `PoolQC`: casa sem piscina.
- `Alley`: sem acesso por beco.
- `Fence`: sem cerca.
- `FireplaceQu`: sem lareira.
- Variáveis de garagem: imóvel sem garagem.
- Variáveis de porão: imóvel sem porão.
- `MiscFeature`: sem recurso extra.

Por isso, a estratégia não é remover automaticamente essas colunas, e sim transformar os nulos em informação útil.

## Estratégia de limpeza

- Preencher nulos semânticos categóricos com `Nenhum`.
- Preencher nulos semânticos numéricos com `0`, quando a ausência da estrutura significar área ou quantidade zero.
- Imputar `LotFrontage` pela mediana do bairro, pois imóveis próximos tendem a ter características de lote parecidas.
- Imputar nulos reais restantes com mediana para variáveis numéricas e moda para categóricas.
- Usar `OneHotEncoder(handle_unknown="ignore")` na próxima etapa, para evitar erro com categorias novas no teste.
- Avaliar outliers extremos apenas no treino, principalmente imóveis com `GrLivArea` muito alta e preço incompatível.
- Evitar data leakage: todos os valores de imputação e encoding devem ser aprendidos no treino e aplicados ao teste pelo pipeline.

## Conclusão

A EDA mostrou que qualidade geral, área, garagem, porão, ano de construção/reforma e bairro são fatores muito relevantes para prever o preço. A limpeza proposta preserva informações de negócio e prepara a base para a construção do pipeline no Modelagem preliminar.
