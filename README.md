# 🧠 Análisis de Texto con NLP y Deep Learning — Data Science III

Proyecto final de la materia **Data Science III** | Diplomatura en Data Science — Coderhouse

---

## 📌 Descripción

Aplicación de técnicas de Procesamiento de Lenguaje Natural (NLP) y Deep Learning sobre un corpus real de noticias de HuffPost. El proyecto compara estrategias de vectorización clásicas (BoW vs TF-IDF) y entrena modelos de clasificación de texto, incluyendo una red neuronal feedforward con Keras/TensorFlow.

---

## 🗃️ Dataset

- **Fuente:** [Kaggle — News Category Dataset (HuffPost)](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
- **Tamaño:** +209.000 noticias
- **Variables:** headline, short_description, category, authors, link, date
- **Categorías:** agrupadas y reducidas para mejorar balance (política, salud, entretenimiento, etc.)

---

## 🔧 Pipeline de procesamiento

### 1. Exploración y limpieza
- Análisis de distribución de categorías y valores nulos
- Unificación de `headline` + `short_description` en una sola columna de texto
- Reagrupación de categorías similares para reducir redundancia

### 2. Preprocesamiento de texto
- Limpieza con **expresiones regulares** (URLs, menciones, hashtags, símbolos especiales)
- **Tokenización** con NLTK
- Eliminación de **stopwords** en inglés
- **Stemming** con PorterStemmer

### 3. Visualización del corpus
- Top 20 palabras más frecuentes (Plotly)
- **WordCloud** del corpus completo preprocesado
- Distribución interactiva de categorías (Plotly)

### 4. Vectorización
| Técnica | Configuración | Shape resultante |
|---|---|---|
| Bag of Words (BoW) | max_features=10.000, N-grams (1,2) | 209.527 × 10.000 |
| TF-IDF | max_features=10.000, N-grams (1,2) | 209.527 × 10.000 |

### 5. Modelos de clasificación
- **Regresión Logística** entrenada con BoW y TF-IDF por separado
- Comparativa de métricas: Accuracy y Macro F1-score
- Matriz de confusión normalizada (Plotly)

| Representación | Accuracy | Macro F1-score |
|---|---|---|
| Bag of Words | 62.15% | ~0.54 |
| TF-IDF | Mayor | Mayor F1 |

### 6. Red Neuronal (Keras / TensorFlow)
- Submuestra de 3.000 noticias para entrenamiento
- Vectorización TF-IDF con vocabulario de 2.000 features
- Codificación de categorías con `LabelEncoder`
- **Arquitectura feedforward:**
  - `Input` → `Dense(64, relu)` → `Dropout` → `Dense(32, relu)` → `Dense(n_clases, softmax)`
- `EarlyStopping` para evitar sobreajuste
- Visualización de curvas de accuracy y loss por época (Plotly)
- Evaluación con Macro F1-score

---

## 📦 Librerías utilizadas

- `pandas`, `numpy`
- `nltk` (tokenización, stopwords, stemming)
- `scikit-learn` (CountVectorizer, TfidfVectorizer, LogisticRegression, LabelEncoder)
- `tensorflow` / `keras` (red neuronal)
- `plotly` (visualizaciones interactivas)
- `matplotlib`, `wordcloud`

---

## 📁 Estructura del repositorio

```
DataScienceIII/
├── ProyectoFinal_DataScienceIII_MeloJuanManuel.ipynb  # Notebook completo
├── News_Category_Dataset_v3.json                       # Dataset original
└── README.md
```

---

## 📚 Contexto académico

**Materia:** Data Science III  
**Diplomatura:** Data Science — Coderhouse  
**Autor:** Juan Manuel Melo  
**GitHub:** [github.com/juanmamelo](https://github.com/juanmamelo)  
**LinkedIn:** [linkedin.com/in/juan-manuel-melo95](https://www.linkedin.com/in/juan-manuel-melo95/)
