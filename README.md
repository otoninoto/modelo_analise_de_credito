# Sistema Inteligente de Análise de Crédito com Deep Learning

Projeto de Inteligência Artificial desenvolvido para simular o processo de concessão de crédito utilizado por instituições financeiras.

---

## 🎯 Objetivo

Desenvolver um modelo preditivo capaz de analisar o perfil de um cliente e sugerir um limite de crédito adequado utilizando técnicas de Machine Learning e Deep Learning.

---

## 📊 Base de Dados

A base utilizada contém aproximadamente 5.000 registros de clientes.

### Variáveis de Entrada (Features)

| Variável | Descrição |
|-----------|-----------|
| Idade | Idade do cliente |
| Salario | Renda mensal em reais |
| Score_Credito | Pontuação de crédito do cliente |

### Variável Alvo (Target)

| Variável | Descrição |
|-----------|-----------|
| Limite_Aprovado | Valor do limite de crédito aprovado |

---

## 🧠 Arquitetura da Rede Neural

Entrada (3 variáveis)

↓

Dense (16 neurônios - ReLU)

↓

Dense (8 neurônios - ReLU)

↓

Dense (1 neurônio - Linear)

↓

Limite de Crédito Previsto

---

## ⚙️ Pipeline de Machine Learning

- Carregamento dos dados
- Separação das variáveis
- Divisão treino/teste
- Normalização com StandardScaler
- Treinamento da Rede Neural
- Avaliação do modelo
- Predição para novos clientes

---

## 📈 Resultados Obtidos

| Métrica | Resultado |
|----------|------------|
| Loss (MSE) | 0.0665 |
| MAE (Normalizado) | 0.2064 |
| MAE em Reais | R$ 634,12 |
| RMSE em Reais | R$ 792,65 |

Os resultados demonstram boa capacidade de generalização do modelo, mantendo um erro médio aproximado de R$ 634 por cliente analisado.

---

## 💻 Simulação de Uso

### Entrada

Idade: 23 anos

Salário: R$ 2.899,00

Score de Crédito: 500

### Saída

Limite de Crédito Sugerido: R$ 4.172,15

---

## 🛠️ Tecnologias Utilizadas

- Python
- TensorFlow
- Keras
- Pandas
- NumPy
- Scikit-Learn

---

## 📚 Conceitos Aplicados

- Deep Learning
- Redes Neurais Artificiais
- Regressão
- Machine Learning
- Normalização de Dados
- Engenharia de Features
- Avaliação de Modelos

---

## 🏦 Aplicação no Mercado Financeiro

- Definição de limites de crédito
- Concessão de crédito pessoal
- Avaliação de risco financeiro
- Pré-aprovação de empréstimos
- Análise de perfil de clientes

---

## 🚀 Melhorias Futuras

- Inclusão de histórico de inadimplência
- Quantidade de empréstimos ativos
- Histórico de pagamentos
- API com FastAPI
- Dashboard com Streamlit
- Deploy em nuvem

---

## 👨‍💻 Autor

Desenvolvido por Guilherme Otoni como projeto de estudo e aplicação prática de Deep Learning no contexto de análise de crédito bancário.