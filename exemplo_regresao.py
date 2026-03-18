import pandas as pd
import numpy as np

obj = pd.Series(["Renda alta","Renda Média","Renda Baixa"])
sheet = {"coluna.1":["A","B","C","D","E"], "coluna2":[50,60,70,80,90,95],"coluna":[12.5,30.7,40.7,80,90]}

tabela = pd.DataFrame.from_dict(sheet, orient='index').transpose()

populacao = pd.read_csv(
    filepath_or_buffer="C:\\Users\\orafa\\OneDrive\\Documents\\ERIMA\\populacao.csv",
    sep=";",
    skiprows=4,
    nrows=5574-4,
    header=None,
    names = ['codigo_ibge', 'municipio','ano','populacao'],
    encoding='latin-1'
)

nascimentos = pd.read_csv(filepath_or_buffer= "C:\\Users\\orafa\\OneDrive\\Documents\\ERIMA\\nascidos.csv", 
                          sep = ";",
                          skiprows=5,
                          nrows=146-5,
                          header=None,
                          names = ["municipio","nascimentos"],
                          encoding='latin-1')


# %%
nascimentos[['codigo_ibge','municipio']] = nascimentos['municipio'].str.split(" ", n=1,expand=True) 


nascimentos = nascimentos[['codigo_ibge','municipio','nascimentos']]


populacao['codigo_ibge'] = populacao['codigo_ibge'].astype(str)

populacao['codigo_ibge'] = populacao['codigo_ibge'].str[0:6]

populacao['codigo_ibge_uf'] = populacao['codigo_ibge'].str[0:2]

populacao = populacao[populacao['codigo_ibge_uf'] == '51']

str(nascimentos)


print(nascimentos.columns)

taxa_natalidade = pd.merge(populacao,nascimentos,on='codigo_ibge',how = 'inner')

print(taxa_natalidade.columns)

print(taxa_natalidade.head)

taxa_natalidade = taxa_natalidade[['codigo_ibge_uf','codigo_ibge','municipio_y','populacao','nascimentos']]

taxa_natalidade['taxa_natalidade'] = (taxa_natalidade['nascimentos']/taxa_natalidade['populacao'])*1000

obitos_infantis = pd.read_csv(filepath_or_buffer="C:\\Users\\orafa\\OneDrive\\Documents\\ERIMA\\obitos_infantis.csv",
                              sep = ";", 
                              skiprows=4,
                              nrows=109-4, 
                              header=None,
                              names=['municipio','obitos'],
                              encoding='latin-1')

taxa_obitos_infantis = pd.merge(populacao,obitos_infantis,on= 'codigo_ibge',how='left')

print(taxa_obitos_infantis.head)

print(taxa_obitos_infantis.columns)

taxa_obitos_infantis = taxa_obitos_infantis[['codigo_ibge_uf','codigo_ibge','municipio_x','populacao','obitos']]

taxa_obitos_infantis['taxa_obitos'] = (taxa_obitos_infantis['obitos']/taxa_obitos_infantis['populacao'])*1000

taxas = pd.merge(taxa_natalidade,taxa_obitos_infantis,on='codigo_ibge',how='inner')

print(taxa_obitos_infantis.columns)

print(taxas.columns)

taxas = taxas[['codigo_ibge','municipio_y','populacao_x','nascimentos','obitos','taxa_natalidade','taxa_obitos']]

taxas['obitos'].fillna(0,inplace=True)

taxas['taxa_obitos'].fillna(0,inplace=True)

matriz_correlacao = taxas['taxa_obitos'].corr(taxas['taxa_natalidade'])

print(f"Correlação de Pearson: {matriz_correlacao:.4f}")

print(taxas.columns)

matriz_correlacao2 = taxas[['nascimentos', 'obitos','taxa_natalidade', 'taxa_obitos']]

matriz_correlacao2 = taxas[['nascimentos', 'obitos','taxa_natalidade', 'taxa_obitos']].corr()

print(taxas)

taxas.rename(columns={'municipio_y':'municipio'}, inplace=True)

taxas.rename(columns={'populacao_x':'populacao'}, inplace=True)

from sklearn.linear_model import LinearRegression

import matplotlib.pyplot as plt

reg = LinearRegression()

reg.fit(taxas[['taxa_natalidade']], taxas['taxa_obitos'])


previsoes = reg.predict(taxas[['taxa_natalidade']])

print("Coeficiente de inclinação (beta):", reg.coef_[0])
print("Interceptação (alpha):", reg.intercept_)

plt.scatter(taxas['taxa_natalidade'], taxas['taxa_obitos'], color='blue', label='Dados Reais')
plt.plot(taxas['taxa_natalidade'], previsoes, color='red', label='Linha de Regressão')
plt.xlabel('Taxa de Natalidade')
plt.ylabel('Taxa de Óbitos')
plt.title('Regressão Linear: Taxa de Óbitos vs Taxa de Natalidade')
plt.legend()
plt.show()
