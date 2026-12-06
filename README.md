# coursework_6

# Применение ансамблевых методов для классификации изображений

Классификация фрагментов изображений COCO 2017 по 15 классам
с помощью ансамблевых методов (bagging, boosting, voting, stacking)
на 44 признаках (геометрия bbox, средний цвет, гистограммы HSV, HOG).
Работает на CPU без GPU.

# Установка

pip install opencv-python scikit-learn numpy pandas matplotlib seaborn ijson scipy statsmodels joblib

# Запуск

Указать путь к датасету:

  export COCO_DIR=/path/to/coco_data     (Linux/macOS)\
  set COCO_DIR=D:\path\to\coco_data      (Windows)



# Структура каталога COCO

  coco_data/\
    annotations/\
      instances_train2017.json\
      instances_val2017.json\
    images/\
      train2017/\
      val2017/

# Файлы в папке results

Рисунки (PNG):

  01_dataset_head.png        первые строки исходного DataFrame\
  02_class_dist.png          распределение классов в train и val\
  03_clean_report.png        этапы очистки данных\
  04_feat_hists.png          гистограммы ключевых признаков\
  05_train_val.png           размеры выборок train / val / test\
  06_models_bar.png          сравнение 12 моделей по macro-F1\
  07_confusion_matrix.png    матрица ошибок лучшей модели\
  08_progression.png         кривая усложнения ансамблей\
  09_improvements.png        отбор признаков и устойчивость\
  10_corr_matrix.png         матрица корреляций 44 признаков\
  11_corr_pairs.png          пары признаков с r >= 0.85\
  12_significance.png        статистическая значимость моделей\
  13_feature_rationale.png   обоснование признаков

#Таблицы и отчёты (CSV / TXT):

```  feature_stats.csv          описательные статистики 44 признаков\
  feature_rationale.csv      обоснование признаков (MI, F, RFE)\
  corr_pearson.csv           матрица корреляций Пирсона\
  corr_spearman.csv          матрица корреляций Спирмена\
  corr_pairs.csv             пары признаков с |r| >= 0.85\
  train_val.txt              размеры выборок и проверка утечки\
  metrics.csv                метрики всех 12 моделей (CV и тест)\
  cv_fold_scores.csv         оценки по 10 фолдам для каждой модели\
  significance.csv           Фридман, t, Уилкоксон, знаки, Холм\
  feature_selection.csv      отбор признаков 8 методами\
  fs_compare.csv             качество на 44 и на 15 признаках\
  robustness.csv             устойчивость к шуму и объёму данных\
  classification_report.txt  точность, полнота, F1 по классам
```
Модель:

  model.pkl                  обученная модель Stacking (~56 МБ)


# Использование сохранённой модели

Модель использует 44 признака: 8 геометрических, 3 средних цвета,
9 значений HSV-гистограмм, 24 значения HOG.
Ещё 4 признака (яркость, разброс, плотность границ, дисперсия Лапласиана)
вычисляются только для предварительного анализа и в модель не входят.

```  
  import joblib
  payload = joblib.load("results/model.pkl")
  model    = payload["model"]
  features = payload["base_features"]
  classes  = payload["classes"]

  y_pred  = model.predict(X_new)
  y_proba = model.predict_proba(X_new)
```
Порядок столбцов X_new должен совпадать с payload["base_features"].
```
model.pkl содержит словарь (payload) с ключами:
   "model"         — обученный объект StackingClassifier
   "base_features" — список 44 имён признаков в том порядке,
                     в котором модель обучалась
   "classes"       — список 15 строковых метк классов
                     (порядок соответствует индексам, которые
                      возвращает model.predict)
   "features"      — полный список 48 имён
   "sklearn"       — версия sklearn на момент сохранения
   "python"        — версия Python на момент сохранения
```

# requirements.txt

numpy>=1.24\
pandas>=2.0\
scikit-learn>=1.3\
opencv-python>=4.8\
matplotlib>=3.7\
seaborn>=0.12\
ijson>=3.2\
scipy>=1.10\
statsmodels>=0.14\
joblib>=1.3