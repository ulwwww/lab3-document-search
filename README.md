# Лабораторная № 3. Поиск по Pro Git

## Запуск

Python 3.12, модель `multilingual-e5-small`

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python encoder.py
.venv/bin/python build_corpus.py
.venv/bin/python run.py
```

Результаты сохраняются в `results/`. [Таблица метрик](metrics.csv) и [отчёт с примерами](report.pdf).

[Корпус](progit-ru.zip) собран по главам 2, 3, 6 и 7 [русского издания Pro Git](https://git-scm.com/book/ru/v2).
