import pandas as pd
import numpy
from scipy import stats
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.linear_model import LinearRegression

df = pd.read_csv("aluguel.csv", sep=";")

# Selecionar colunas relevantes
df_limpo = df[['Valor', 'Area']].dropna()

valores = df_limpo['Valor']
areas = df_limpo['Area']
#-------MMM----------

x = numpy.mean(valores)

print(f"Média: {x}")

y = numpy.median(valores)

print(f"Mediana: {y}")

z = stats.mode(valores, keepdims = True).mode[0]

print(f"Moda: {z}")
#-------MMM----------

#desvio padrão-----------------------------

dp = numpy.std(valores , ddof = -1)

print(f"Desvio Padrão: {dp}")


#desvio padrão-----------------------------

#Regressão Linear-----------------------------

plt.scatter(valores, areas, alpha=0.5, label="Dados")

regr = LinearRegression()
regr.fit(valores.values.reshape(-1, 1), areas.values)

x_range = numpy.linspace(valores.min(), valores.max(), 100).reshape(-1, 1)
y_pred = regr.predict(x_range)


plt.scatter(valores, areas, alpha=0.5, label="Dados")
plt.plot(x_range, y_pred, color="green", label="Regressão Linear")
plt.xlabel("Valor do Aluguel (R$)")
plt.ylabel("Área (m²)")
plt.title("Regressão Linear")
plt.show()



#Regressão Linear-----------------------------

#Regressão Multipla-----------------------------



regr = linear_model.LinearRegression()
regr.fit(valores.values.reshape(-1, 1), areas.values)

predictedCondominio = regr.predict([[2300]])
print(f"Regressão Multipla: {predictedCondominio[0]:.2f}")

#Regressão Multipla-----------------------------






