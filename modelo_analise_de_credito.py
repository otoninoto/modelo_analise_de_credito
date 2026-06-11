# celula 1: importando as bibliotecas
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Bloqueia avisos bobos do TensorFlow

import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# celula 2: carregando os dados
df = pd.read_csv('limites_de_credito_5000_registros.csv')

print('Visualizando os primeiros registros da base:\n')
print(df.head())

# celula 3: separando entradas e saida
x = df[['Idade', 'Salario', 'Score_Credito']]
y = df[['Limite_Aprovado']]

print('\nVariáveis de entrada:')
print(x.head())

print('\nVariável alvo:')
print(y.head())

# celula 4: separando treino e teste
x_treino, x_teste, y_treino, y_teste = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

print('\nTamanho do conjunto de treino:', x_treino.shape)
print('\nTamanho do conjunto de teste:', x_teste.shape)

# celula 5: normalizando as entradas e o alvo
normalizador_x = StandardScaler()
x_treino_norm = normalizador_x.fit_transform(x_treino)
x_teste_norm = normalizador_x.transform(x_teste)

normalizador_y = StandardScaler()
y_treino_norm = normalizador_y.fit_transform(y_treino.values.reshape(-1, 1))
y_teste_norm = normalizador_y.transform(y_teste.values.reshape(-1, 1))

# celula 6: construindo a rede neural de regressao
tf.random.set_seed(42)

modelo_limite = keras.Sequential([
    keras.layers.Dense(16, activation='relu', input_shape=(3,)),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(1)
])

modelo_limite.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

print("\n--- Estrutura da Rede Neural ---")
modelo_limite.summary()

# celula 7: treinando o modelo
print('\nTreinando o avaliador de limites...\n')

historico = modelo_limite.fit(
    x_treino_norm,
    y_treino_norm,
    epochs=100,
    validation_split=0.2,
    verbose=1
)

print('\nTreinamento concluído!')

# celula 8: avaliando o modelo
perda, mae = modelo_limite.evaluate(x_teste_norm, y_teste_norm, verbose=0)

print(f'\nPerda no teste (escala normalizada): {perda:.4f}')
print(f'MAE no teste (escala normalizada): {mae:.4f}')

# celula 9: convertendo previsoes para reais
previsoes_norm = modelo_limite.predict(x_teste_norm, verbose=0)
previsoes_reais = normalizador_y.inverse_transform(previsoes_norm)

y_teste_reais = y_teste.values.reshape(-1, 1)
mae_reais = mean_absolute_error(y_teste_reais, previsoes_reais)
rmse_reais = np.sqrt(mean_squared_error(y_teste_reais, previsoes_reais))

print(f'\nErro Médio Absoluto (MAE) em reais: R$ {mae_reais:.2f}')
print(f'Raiz do Erro Quadrático Médio (RMSE) em reais: R$ {rmse_reais:.2f}\n')

# celula 10: testando um novo cliente com interface dinâmica no terminal
print("="*50)
print("🤖 SISTEMA DE ANÁLISE DE CRÉDITO - INTELIGÊNCIA ARTIFICIAL")
print("="*50)

idade_input = int(input("Digite a Idade do cliente: "))
salario_input = float(input("Digite o Salário do cliente (R$): "))
score_input = int(input("Digite o Score de Crédito (300-1000): "))

cliente_novo = pd.DataFrame({
    'Idade' : [idade_input],
    'Salario' : [salario_input],
    'Score_Credito' : [score_input]
})

cliente_norm = normalizador_x.transform(cliente_novo.values)
limite_previsto_norm = modelo_limite.predict(cliente_norm, verbose=0)
limite_real = normalizador_y.inverse_transform(limite_previsto_norm)

print("-"*50)
print(f"📊 RESULTADO DA AVALIAÇÃO:")
print(f"  • Idade: {idade_input} anos")
print(f"  • Salário: R$ {salario_input:,.2f}")
print(f"  • Score: {score_input}")
print("-"*50)
print(f"💰 LIMITE DE CRÉDITO SUGERIDO: R$ {limite_real[0][0]:,.2f}")
print("="*50)