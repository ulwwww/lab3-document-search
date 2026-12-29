# Лабораторная № 3. Поиск по Pro Git

На [30 вопросах](questions.json) сравнила обычный поиск и поиск с учётом оглавления. Во втором случае нужный раздел чаще попадал в первую пятёрку (17 раз вместо 16), но реже оказывался первым (2 раза вместо 7).

## Запуск

Нужен Python 3.12. При первом запуске скачается модель `multilingual-e5-small` (около 490 МБ).

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python encoder.py
.venv/bin/python build_corpus.py
.venv/bin/python run.py
```

Результаты сохраняются в `results/`. [Таблица метрик](metrics.csv) и [отчёт с примерами](report.pdf).

[Корпус](progit-ru.zip) собран по главам 2, 3, 6 и 7 [русского издания Pro Git](https://git-scm.com/book/ru/v2). Scott Chacon, Ben Straub. [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
