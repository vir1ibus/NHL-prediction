# Проверки ICE EDGE

Запускайте команды из каталога с `ice_control.py`.

| Команда | Что проверяет |
|---|---|
| `python -B -m unittest discover -s tests -p "test_*.py"` | Тесты из `unit/`, включая хранение, сроки публикации, данные и обучение. |
| `python ice_control.py verify --deep` | Все строки рабочей базы, квитанции архивов и подготовленные входы. На время полной сверки остановите фоновую запись. |
| `python -B tests/integration/check_sections.py` | Раздельное чтение и сборку целых выпусков на матчах разных сезонов. |
| `python -B tests/integration/check_money_results.py` | Доступность результатов и статистики MoneyPuck. |
| `python -B tests/integration/check_evidence.py` | Контрольные суммы, воспроизведение метрик на сохранённых результатах в `evidence/`. |
| `python -B -X utf8 tests/integration/model_metrics.py` | Проверяет ориентиры, средние и медианы из окна «О модели» по всем архивным карточкам. Открывает базы только для чтения. |
| `python -B tests/performance/forecast_read.py --games 120 --repeats 5` | Время чтения и декодирования 120 сводок и 120 отдельных игроков, устойчивость контрольных сумм. |
| `python ice_control.py check` | Все основные проверки, повторный расчёт до 12 будущих матчей и ответы локального API при запущенном сайте. |
| `python -B tests/integration/browser_acceptance.py --output runtime/logs/browser` | В установленном Chrome с помощью Playwright проверяет предстоящий матч, завершённую игру и недоступный выпуск. При желании задайте `--version` с полным номером будущего выпуска или уникальным началом номера. |

[Результаты оценки прогнозов](../README.md#качество-прогнозов)
