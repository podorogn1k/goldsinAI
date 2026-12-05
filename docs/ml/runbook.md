# ML-пайплайн на третьем компьютере

Начальные веса — Ultralytics YOLO11n и YOLO11s detect, `yolo11n.pt` и `yolo11s.pt` из релиза
[v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
Для приложения используйте дообученные четырёхклассовые `best.pt` и порог из
итогового `frozen.json`. [Контракт детектора](../detection-contract.md).

## YOLO11n на четырёх классах Houdas Fruit v1

Команда из корня ветки скачивает веса, настройки и отчёты из
[релиза ml-houdas-v1-four-class-yolo11n](https://github.com/podorogn1k/goldsinAI/releases/tag/ml-houdas-v1-four-class-yolo11n).
Файлы проходят проверку SHA‑256 и сохраняются в
`.model-artifacts/ml-houdas-v1-four-class-yolo11n/`.

```powershell
python -m ml.release
$modelDir = Resolve-Path .model-artifacts/ml-houdas-v1-four-class-yolo11n
$env:GOLDSIN_WEIGHTS = Join-Path $modelDir best.pt
$env:GOLDSIN_CONFIDENCE = (Get-Content (Join-Path $modelDir frozen.json) -Raw | ConvertFrom-Json).threshold.ToString([Globalization.CultureInfo]::InvariantCulture)
$env:GOLDSIN_DEVICE = "cpu"
```

Чекпойнт содержит ровно `apple`, `banana`, `pear` и `orange` в этом
порядке. Он совместим с четырёхклассовым веб-детектором. Настройки задаются
до запуска или перезапуска веб-приложения. Порог берётся из файла релиза.

Данные взяты из [Houdas Fruit v1](https://universe.roboflow.com/houdas-workspace-mbdsg/fruit-cokfu/dataset/1).
Эксперимент использует ранее проверенное разбиение Houdas
**2 564 / 531 / 531** для train, validation и test. Разметка сведена к четырём
классам по именам. Кадры с разметкой только вне этих классов служат фоном.
Серии, идентификаторы источника и отложенные кадры сохраняются при конвертации.

```powershell
python -m ml.houdas_four --source <каталог_проверенного_Houdas> --source-config <исходный_dataset.yaml> --out <новый_каталог_данных>
```

Начальные веса взяты из официального релиза Ultralytics v8.3.0. Для
эксперимента использованы seed 42, 50 эпох, batch 4 и размер входа 640.
YOLO11n выбрана по Macro F1 на публичном validation (0,802087 против 0,801968
у YOLO11s). Порог 0,25 зафиксирован до проверки на отложенном test.
`comparison.json` содержит сравнение на validation. `test.json` содержит
результат победителя на 531 отложенном кадре. `validation-summary.json`
содержит поклассовые метрики и результаты проверки веб-детектора на CPU.
`split-report.json` описывает происхождение данных и состав частей.
Собственные train и validation для сдачи описаны в `AGENTS.md`.

## Окружение

Из корня репозитория активируйте отдельное окружение Python 3.12. Пример для
Windows PowerShell и CPU. На Linux активируйте окружение через
`source ../goldsin-venv/bin/activate`.

```powershell
python -m venv ../goldsin-venv
..\goldsin-venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r configs/ml/requirements.txt
python -m pip check
python -m unittest discover -s tests/ml -v
New-Item -ItemType Directory -Force ../goldsin-artifacts | Out-Null
curl.exe --fail --location https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt --output ../goldsin-artifacts/yolo11n.pt
curl.exe --fail --location https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt --output ../goldsin-artifacts/yolo11s.pt
Get-FileHash ../goldsin-artifacts/yolo11n.pt, ../goldsin-artifacts/yolo11s.pt
python -m pip freeze | Out-File -Encoding utf8 ../goldsin-artifacts/environment.txt
```

Для NVIDIA сначала проверьте модель и драйвер через `nvidia-smi`. Установите
совместимые колёса той же пары PyTorch и torchvision по
[инструкции PyTorch](https://pytorch.org/get-started/previous-versions/#v271)
и проверьте `python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"`.
Для GPU передайте `--device 0` в обучении и прогонах оценки. CPU служит
запасным вариантом. Совместимость с GPU третьего компьютера зависит от его драйвера.

Храните данные, веса, отчёты и окружение локально вне checkout или в общей
папке с правами для команды и организаторов. Для переноса сохраните SHA-256
весов, манифесты, `environment.txt`, конфигурацию запуска и хеш коммита.
Используйте доверенные `.pt`: загрузчик PyTorch может исполнять содержимое
контрольной точки.

SHA-256 файлов, скачанных из указанного релиза:

- `yolo11n.pt` — `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
- `yolo11s.pt` — `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`

## Данные

Для запуска без собственной съёмки используйте [режим Roboflow](#запуск-без-собственной-съёмки).

Манифест JSON Lines содержит по одной строке на изображение. Пути считаются
относительно манифеста. Допускаются абсолютные пути на этапе подготовки, но
перед передачей используйте переносимый манифест, созданный командой merge.

```json
{"image":"photos/001.jpg","label":"labels/001.txt","source":"own","series":"session-01"}
```

В метках YOLO каждый объект занимает строку `class x_center y_center width height`
с нормализованными координатами и внутренними ID 0–3. Каждому кадру нужен
файл разметки, в том числе пустой файл для отрицательной сцены. Перед разметкой
сохраните ориентированные RGB-изображения JPEG или PNG. Связанные снимки и
преобразованные копии получают общий ID серии. Проверка на дубликаты сравнивает
декодированные RGB-пиксели, поэтому отдельно просмотрите похожие кадры и
корректность происхождения. Для собственной съёмки проверьте полноту разметки,
включая отдельную рамку на каждый различимый целый банан. Нормы собственного
набора проверяются по каждому классу и по числу положительных и отрицательных
кадров.

```powershell
python -m ml.data split ../goldsin-artifacts/own.jsonl --out ../goldsin-artifacts/own-split.jsonl --seed 42
python -m ml.data validate ../goldsin-artifacts/own-split.jsonl
```

Разбиение ищет допустимый вариант целыми сериями. При дефиците добавьте снимки
или укажите `split: "train"` / `split: "val"` вручную и запустите валидацию.
Для первого запуска только на собственных кадрах команда merge принимает один
манифест. Roboflow служит единственным публичным источником и пополняет
только train. Validation состоит из собственной съёмки.
Доступ к данным и весам предоставляйте с учётом их лицензий.
[Лицензирование Ultralytics](https://www.ultralytics.com/license).

### Roboflow Fruit Detection and Classification v2 — Deep Learning Course

Карточка проекта указывает CC BY 4.0 и четыре класса: apple, banana, pear
и orange. Roboflow показывает 4 055 изображений в экспорте до фильтрации, из них 3 549 train,
337 valid и 169 test. Экспорт растягивает изображения до 600×600 и создаёт
три выхода на обучающий пример, включая поворот, кадрирование и изменение
цвета. Происхождение кадров, число оригиналов и пригодность исходного
разбиения предстоит проверить по ZIP.
[Карточка проекта](https://universe.roboflow.com/deep-learning-course-yzjin/fruit-detection-and-classification).

[На странице версии 2](https://universe.roboflow.com/deep-learning-course-yzjin/fruit-detection-and-classification/dataset/2) выберите
Download → YOLOv11 → Download ZIP. При запросе войдите в Roboflow.
Храните ZIP, атрибуцию и материалы аудита вне Git. Импорт работает
с локальным экспортом, поэтому API-ключ для команд ниже не нужен.

```powershell
python -m ml.download roboflow-fruits --version 2 --archive ../goldsin-artifacts/fruit-detection-and-classification-v2.zip --out ../goldsin-artifacts/fruits-review
```

Первый запуск создаёт каталог для просмотра с `audit.json`, изображениями и
пересчитанными метками. Он читает только исходный train. Классы сопоставляются
по именам в `data.yaml`. Кадры без целевых рамок или с отсутствующей,
повторной либо некорректной разметкой отклоняются. В отчёте указаны группы имён
до суффикса `.rf.` и количество точных копий по декодированным пикселям.
Группа имени помогает найти варианты. Она может пропустить переименованные копии.

Просмотрите кандидатов вместе с рамками. Исключите кадры с пропущенными
фруктами, дублирующими рамками, нарезанными фруктами или спорной разметкой.
Проверьте, что метка orange относится к настоящему апельсину. Исключите
кадры, где этой меткой размечен лимон, мандарин или рисунок на упаковке либо экране.
Проверьте похожие кадры и совпадения с собственной съёмкой, особенно
с validation. Оставляйте один пригодный кадр на оригинал.
В материалах аудита запишите доступные сведения об авторе и источнике
кадра, причины исключений и преобразования. Укажите авторство Deep Learning Course,
ссылку на версию, лицензию CC BY 4.0 и сделанные преобразования.

Сохраните `fruits-approved.json` с `archive_sha256` из `audit.json`
и массивом `approved` из значений `member` только у проверенных кадров.
Пример элемента массива — `"train/images/photo_jpg.rf.example.jpg"`.
Повторный импорт сверяет SHA-256 и отклоняет точные копии и варианты одной
группы имён среди одобренных кадров. При объединении проверяются также
точные пиксельные совпадения с остальными источниками.

```powershell
python -m ml.download roboflow-fruits --version 2 --archive ../goldsin-artifacts/fruit-detection-and-classification-v2.zip --approved ../goldsin-artifacts/fruits-approved.json --out ../goldsin-artifacts/fruits
python -m ml.data merge ../goldsin-artifacts/own-split.jsonl ../goldsin-artifacts/fruits/manifest.jsonl --out ../goldsin-artifacts/merged-roboflow
```

Фактический ZIP Roboflow в этой проверке получить не удалось. До обучения
проверьте экспорт, происхождение кадров и итоговую статистику после аудита.

### Запуск без собственной съёмки

Режим ниже использует только Fruit Detection and Classification v2. Для сдачи `AGENTS.md`
по-прежнему указывает собственную съёмку как отдельное требование. Метрики
разбиения Roboflow описывают перенос только между группами этого датасета.

#### Проверенный ZIP с последовательными кадрами

В проверенном архиве соседние кадры одной сцены пересекают исходные train,
validation и test. Повторное случайное разбиение по имени одного кадра эту
проблему сохраняет. Для эксперимента на этом ZIP используйте:

```powershell
$artifacts = "../goldsin-artifacts"
$split = "$artifacts/roboflow-sequence"
python -m ml.sequence --archive "$artifacts/fruit-detection-and-classification-v2.zip" --out $split
```

Команда сверяет SHA-256 конкретного экспорта, оставляет диапазоны кадров
1688–1810 и 2090–2310 для validation и test, берёт там только кадры из
исходных неаугментированных частей, оставляет буфер 40 номеров вокруг
диапазонов и исключает обучающие кадры с близкими визуальными хешами.
`manifest.jsonl` содержит train и validation. `test.jsonl` хранит test отдельно.
В выборках остаются кадры из одной постановки, поэтому результат показывает
качество внутри этого архива. Для оценки на экранах, упаковках и похожих
цитрусовых нужны отдельные проверочные кадры.

На ZIP с SHA-256 `fe314dfb629fc507f6765da0c997ffa276fcdc7e384631ddf0e967feef1dd7f6`
получено 1 181 кадр train, 34 validation и 67 test. В каждой части есть все
четыре класса. Отрицательных кадров в этом разбиении нет.

Для обучения используйте сценарий ниже и замените в нём строку с `$split`
на `$split = "$artifacts/roboflow-sequence"`. На проверенной RTX 3080
для пробного запуска используйте `$device = "0"` и одинаковый
`--batch 4` для обеих моделей.

#### Экспорт с подтверждёнными независимыми группами

Дважды передайте `--all-splits`, чтобы проверить исходные train, valid и test
вместе и собрать новое разбиение. В аудите оставляйте по одному снимку на
оригинал. Исключайте аугментированные и переименованные копии независимо от
исходной папки. Импорт показывает кадр с пустым файлом разметки как
`negative_candidate`. Одобряйте его только после проверки, что в кадре
нет ни одного из четырёх целевых фруктов. Кадры без файла разметки пропускаются.
Для нового ZIP используйте свежие каталоги и список кандидатов.

```powershell
$artifacts = "../goldsin-artifacts"
$archive = "$artifacts/fruit-detection-and-classification-v2.zip"
python -m ml.download roboflow-fruits --version 2 --all-splits --archive $archive --out "$artifacts/public-review"
# После ручного аудита сохраните public-approved.json с SHA-256 и списком approved.
python -m ml.download roboflow-fruits --version 2 --all-splits --archive $archive --approved "$artifacts/public-approved.json" --out "$artifacts/public-approved"
python -m ml.data split --roboflow-only "$artifacts/public-approved/manifest.jsonl" --seed 42 --out "$artifacts/roboflow-split"
```

Целевые доли по группам составляют примерно 70% train, 15% validation и
15% test. Для малого набора доли могут сместиться. Проверьте числа кадров,
отрицательных сцен и объектов по классам в напечатанном отчёте. При дефиците
добавьте независимые одобренные группы или увеличьте число попыток
разбиения через `--attempts`. Храните `test.jsonl` для финального прогона.

```powershell
$split = "$artifacts/roboflow-split"
$device = "cpu"
$common = @("--roboflow-only", "--manifest", "$split/manifest.jsonl", "--device", $device)
foreach ($model in @("yolo11n", "yolo11s")) {
    $run = "$artifacts/public-$model"
    python -m ml.train @common --weights "$artifacts/$model.pt" --out "$run" --seed 42 --epochs 50 --batch 8 --imgsz 640 --workers 0
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $model" }
    python -m ml.evaluate val @common --weights "$run/fit/weights/best.pt" --frozen "$run/frozen.json" --out "$run/val.json"
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for $model" }
}
$comparison = "$artifacts/public-comparison.json"
python -m ml.compare --yolo11n "$artifacts/public-yolo11n/val.json" --yolo11s "$artifacts/public-yolo11s/val.json" --out $comparison
if ($LASTEXITCODE -ne 0) { throw "Validation comparison failed" }
$winner = (Get-Content -Raw $comparison | ConvertFrom-Json).selected_model
$run = "$artifacts/public-$winner"
python -m ml.evaluate test --roboflow-only --manifest "$split/test.jsonl" --device $device --weights "$run/fit/weights/best.pt" --frozen "$run/frozen.json" --comparison $comparison --out "$run/test.json"
```

Группы распределяются ориентировочно в долях 70/15/15. В каждой части
должны быть все четыре класса. Если аудиту удалось подтвердить отрицательные
кадры минимум в трёх независимых группах, каждая часть также получает
отрицательные примеры. Сохраните распечатанную статистику разбиения.

Только validation используется для выбора модели и порога. Результат test
публикуется отдельным отчётом с теми же зафиксированными весами и порогом.

## Обучение и дообучение

Запускайте только по готовности данных. Начальный запуск использует публичные
и собственные train-кадры. Для отдельного дообучения используйте его лучшие
веса и явно ограничьте train собственной съёмкой. Выходные каталоги должны быть
новыми.

```powershell
python -m ml.train --manifest ../goldsin-artifacts/merged-roboflow/manifest.jsonl --weights ../goldsin-artifacts/yolo11n.pt --out ../goldsin-artifacts/initial --device cpu --epochs 50 --batch 8 --imgsz 640 --seed 42
python -m ml.train --manifest ../goldsin-artifacts/merged-roboflow/manifest.jsonl --weights ../goldsin-artifacts/initial/fit/weights/best.pt --out ../goldsin-artifacts/final --own-only --device cpu --epochs 20 --batch 8 --imgsz 640 --seed 42
```

По умолчанию используются CPU, 50 эпох, batch 8, 640 пикселей, seed 42 и 0
воркеров. Инференс фиксирован на 640 для согласованности с вебом. Ultralytics
записывает `fit/args.yaml`, `fit/results.csv`, веса `best.pt` и `last.pt`.
Рядом сохраняются версия кода, хеши входных файлов, конфигурация и отчёт
проверки. Для копии исходников без Git передайте `--code-version <SHA>`.

Для сравнения двух моделей соберите свежий `merged-roboflow` и используйте
один checkout, окружение и устройство. На каждом этапе используйте одинаковые
гиперпараметры, манифест и порядок кадров. После каждого запуска сверяйте
хеши манифеста и образцов в `run.json`. Выходы разделены по модели и этапу.

```powershell
$artifacts = "../goldsin-artifacts"
$manifest = "$artifacts/merged-roboflow/manifest.jsonl"
$device = "cpu"
$common = @("--manifest", $manifest, "--device", $device, "--batch", "8", "--imgsz", "640", "--seed", "42", "--workers", "0")
foreach ($model in @("yolo11n", "yolo11s")) {
    $run = "$artifacts/compare-$model"
    python -m ml.train @common --weights "$artifacts/$model.pt" --out "$run/initial" --epochs 50
    if ($LASTEXITCODE -ne 0) { throw "Initial training failed for $model" }
    python -m ml.train @common --weights "$run/initial/fit/weights/best.pt" --out "$run/final" --epochs 20 --own-only
    if ($LASTEXITCODE -ne 0) { throw "Fine-tuning failed for $model" }
    python -m ml.evaluate val --manifest $manifest --device $device --weights "$run/final/fit/weights/best.pt" --frozen "$run/frozen.json" --out "$run/val.json"
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for $model" }
}
python -m ml.compare --yolo11n "$artifacts/compare-yolo11n/val.json" --yolo11s "$artifacts/compare-yolo11s/val.json" --out "$artifacts/comparison.json"
```

Сравнение проверяет совпадение хешей изображений и меток собственного
validation и настроек инференса. Каждый порог подбирается на этом же
validation. Побеждает максимальный Macro F1, при равенстве — более высокий
mAP50:95, затем меньшая общая MAE подсчёта и, при полном равенстве, YOLO11n.
Отчёт содержит обязательные метрики и скорость обеих моделей. До открытия
organizer сохраните `comparison.json`, выбранные `final/fit/weights/best.pt`,
`frozen.json`, их SHA-256 и версию кода. В последующих командах batch и
organizer подставьте веса и `frozen.json` из каталога выбранной модели.

## Оценка и пакетный прогон

Сначала оцените собственный validation и зафиксируйте настройки. Порог
выбирается максимизацией Macro F1 среди 0.05, 0.10, …, 0.95. При равенстве
используется больший порог. Precision, Recall и F1 считаются по поклассовому
сопоставлению один-к-одному при IoU ≥ 0.50. mAP — среднее четырёх классов,
AP использует интерполяцию в 101 точке и прогнозы от 0.001 после NMS.
mAP50:95 усредняет IoU от 0.50 до 0.95 с шагом 0.05. MAE — среднее по всем
кадрам абсолютной разницы счётчиков, отдельно для каждого класса и общего
числа фруктов. Отрицательные кадры учитываются. Скорость измеряется после
прогрева, по одному изображению, включая чтение и декодирование.

```powershell
python -m ml.evaluate val --manifest ../goldsin-artifacts/merged-roboflow/manifest.jsonl --weights ../goldsin-artifacts/final/fit/weights/best.pt --frozen ../goldsin-artifacts/frozen.json --out ../goldsin-artifacts/val.json
python -m ml.batch --images ../goldsin-artifacts/demo --weights ../goldsin-artifacts/final/fit/weights/best.pt --frozen ../goldsin-artifacts/frozen.json --out ../goldsin-artifacts/demo.json
```

До открытия набора организаторов сохраните хеш `frozen.json` вместе с версией
кода и весами. Оценочный манифест организаторов хранится отдельно, его записи
содержат `source: "organizer"` и `split: "organizer"` с размеченными YOLO-рамками.
Если эталонная разметка остаётся у организаторов, выполните `ml.batch` по их
папке с фотографиями и передайте предсказания без локального отчёта качества.

```powershell
python -m ml.data validate --organizer ../goldsin-artifacts/organizer.jsonl
python -m ml.evaluate organizer --manifest ../goldsin-artifacts/organizer.jsonl --weights ../goldsin-artifacts/final/fit/weights/best.pt --frozen ../goldsin-artifacts/frozen.json --out ../goldsin-artifacts/organizer.json
```

Оба отчёта содержат автоматические предсказания. Формат сдачи организаторов
потребует отдельного преобразования, когда его объявят. В настройках веба
укажите тот же checkpoint, устройство и порог. Сравните пробный JPEG с EXIF
и прозрачный PNG в вебе и пакетном прогоне перед сдачей.

## Проверено при подготовке

В обновлении с Fruits и YOLO11s прошли девять тестов на Windows с Python
3.12.0, включая импорт искусственного ZIP и сравнение отчётов. Оба
официальных checkpoint загружены и выполнили пробный инференс на CPU.
Проверка `pip check` прошла. Обучение и оценку реального validation в этом
обновлении не запускали.

Предыдущая проверка YOLO11n:

Windows, Python 3.12.14, PyTorch 2.7.1+cpu и Ultralytics 8.3.228.
Прошли семь автоматических тестов и проверка зависимостей pip.
Проверены загрузка исходных весов и пакетный прогон на CPU с тестовой
контрольной точкой.
Одна короткая эпоха обучения на искусственных изображениях проверила
путь от манифеста до сохранения best.pt. Реальная съёмка команды, финальные
веса, набор организаторов и CUDA третьего компьютера требуют отдельных проверок.
