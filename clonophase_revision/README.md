# ClonoPhase revision runner

The public install is the repository-root project `clonophase` version `0.1.0.dev3` (MIT). This directory is the regional estimator. Its internal label stays `0.2.0`. Install from the repository root with `python -m pip install -e ".[test]"`. Do not install this directory as a separate project. `config.example.yaml` is the path template. `config.local.yaml` is a machine file and is not part of the public distribution.

Переносимый расчёт для проверки текущей статьи. Скрипт не изменяет исходные матрицы, не выбирает пороги по результатам и не публикует данные.

Пороги зафиксированы заранее: глубина РНК 20, не меньше 8 клеток, доля одной клетки не больше 0.5, не меньше 8 SNP и 4 блоков на окно, пороги 0.005 и 0.015. Аллельный контраст считается как раннее минус позднее. Для общего числа копий и CPM сохраняется направление log2(позднее/раннее), где эти величины пересчитываются.

## Команда

Из каталога `clonophase_revision`:

```bash
PYTHONPATH=src python -m pytest
PYTHONPATH=src python -m clonophase_revision --config config.local.yaml --outdir results
```

`config.example.yaml` задаёт те же поля без локальных путей. В коде библиотеки нет абсолютных домашних путей и нет временных каталогов предыдущего запуска.

Таблицы в `results/` записаны интерпретатором `/usr/bin/python3` 3.12.3 (NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, scikit-learn 1.4.1.post1). Это зафиксировано в `results/resources.json`. Закреплённый в `pyproject.toml` набор (NumPy 2.5.2, pandas 2.2.3, SciPy 1.16.0, scikit-learn 1.6.1) — целевое окружение, а не то, которым посчитаны эти таблицы. `smoke.py` запускался через `python3` из Anaconda 3.13.5; его вывод побайтно совпал с `smoke_output.txt`. `tests/test_core.py`: 8 passed на 3.12.3 (pytest 7.4.4) и на 3.13.5 (pytest 8.3.4, NumPy 2.5.2). Повторный численный прогон таблиц на 3.13.5 не выполнялся. Логи: `results/logs/`.

## Что считается

- Исходное соединение CN-бинов и исправленное: позиция получает копию только при единственном покрывающем закрытом интервале.
- Исходный режим сохраняет BAF 0 и 1. Исправленный удаляет их и заново применяет пороги по клеткам и весу. Потеря покрытия остаётся пропуском, а не нулём.
- Для SA604 `clone_id` и `clone_label` не выбираются молча.
- РНК-ранжирование S, T, A, сдвиг частоты и F2 с бюджетом 10% и тем же перемешиванием меток пассажа.
- Leave-one-gene-out для SA1035 chr11:125–135.5 Mb и отдельно SA609 chr12:120–130 Mb. Аннотация GENCODE v19, точное перекрытие, 3000 пересэмплирований клеток.
- Состав библиотек и Hallmark 2020. GO, KEGG и Reactome не запускаются: наборов нет локально.
- Kim et al. 2018 оценивается по метаданным ENA, без загрузки чтений.

## Результаты

Таблицы и рисунки пишутся в каталог `--outdir`. Скрипт не создаёт `REPORT.md`: отчёт этого прогона лежит в `results/REPORT.md` и написан по уже посчитанным таблицам. Повторный запуск перезаписывает CSV и рисунки в `--outdir` и не подбирает пороги. Исходные матрицы пациентов в результат не копируются.

SA535 остаётся контролем качества, а не биологическим контрастом.
