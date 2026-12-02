# Запуск прототипа

Из корня репозитория в PowerShell: `$env:PYTHONPATH="$PWD\src"` (Linux: `export PYTHONPATH=src`). Python 3.10+. Для MLflow отдельно установить `python -m pip install mlflow`; для OpenAI backend — `openai`. Не заменять существующий pyproject.toml шаблона.

- `python -m unittest discover -s tests -v`
- `python scripts/run_retrieval.py --gold data/annotations/retrieval/dev.jsonl --output results/baseline/retrieval_diagnostic.json`
- `python scripts/demo_resource.py "кладка внутренних стен из кирпича толщиной 380 мм" --k 5`
- `python -m nir_project.baselines.local_nlp --input data/annotations/dev.jsonl --output results/baseline/dev_B3_diagnostic.jsonl`
- `python scripts/run_evaluation.py data/annotations/dev.jsonl results/baseline/dev_B3_diagnostic.jsonl`
- `python -m nir_project.baselines.llm_baseline --input data/annotations/dev.jsonl --config B0 --model qwen2.5:7b --output results/baseline/dev_B0_predictions.jsonl` (требует рабочую Ollama; B1/B2 аналогично).
- `python scripts/log_experiment.py --method S0 --artifact results/baseline/retrieval_diagnostic.json --metrics-json results/baseline/retrieval_diagnostic.json -- python scripts/run_retrieval.py --gold data/annotations/retrieval/dev.jsonl --output results/baseline/retrieval_diagnostic.json`

## Ограничения
Поиск по физическим страницам шести нормативных документов; синтетическая история не индексируется. Три DEV-запроса имеют только известные релевантные страницы, не исчерпывающую разметку; показатели поиска диагностические. TEST поиска не размечен. 40 фрагментов сопоставлены с текстовым корпусом после нормализации пробелов, не проверены визуально по PDF; контекст и табличные столбцы требуют отдельной проверки. B3 расширен на четыре типа отношений, но не поддерживает полноценно таблицы ГЭСН, условия, альтернативы и свойства. Strict-метрика не проверяет семантику цитаты и группировку альтернатив. LLM и MLflow не запускались в среде подготовки; MLflow-обёртка не проверена интеграционно. Диагностика не является итоговым экспериментом. Удалить старые results/baseline/requests.jsonl и smoke.txt из Git вручную, если они уже загружены.
