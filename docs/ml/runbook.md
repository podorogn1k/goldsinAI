# ML-пайплайн на третьем компьютере

Начальные веса — Ultralytics YOLO11n и YOLO11s detect, `yolo11n.pt` и `yolo11s.pt` из релиза
[v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
Для приложения используйте дообученные четырёхклассовые `best.pt` и порог из
итогового `frozen.json`. [Контракт детектора](../detection-contract.md).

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
python -m ml.download kaggle --out ../goldsin-artifacts/kaggle
python -m ml.download open-images --per-class 25 --out ../goldsin-artifacts/oid
python -m ml.data merge ../goldsin-artifacts/own-split.jsonl ../goldsin-artifacts/kaggle/manifest.jsonl ../goldsin-artifacts/oid/manifest.jsonl --out ../goldsin-artifacts/merged
```

Разбиение ищет допустимый вариант целыми сериями. При дефиците добавьте снимки
или укажите `split: "train"` / `split: "val"` вручную и запустите валидацию.
Для первого запуска только на собственных кадрах команда merge принимает один
манифест. В смешанный набор публичные кадры попадают только в train.

- [Fruit Images for Object Detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection)
  — стартовый набор из PDF. Используется исходный train. Рамки VOC переводятся
  в YOLO, нулевые размеры XML заменяются размером изображения. Если прямое
  скачивание недоступно, скачайте ZIP на странице источника и передайте
  `--archive путь/к/fruit.zip`. Условия использования указаны на странице набора.
- [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) —
  официальный validation источника служит внешним train проекта. Поднабор
  детерминирован по ID и включает груши. Кадры с целевой групповой рамкой,
  изображением фрукта или объектом внутри упаковки исключаются по флагам
  набора. `--per-class` задаёт целевой объём. Если допустимых кадров меньше,
  скрипт печатает набранный объём по классам. Проверяйте условия аннотаций и права на каждое изображение при
  перераспространении. [Условия Open Images](https://storage.googleapis.com/openimages/web/factsfigures_v7.html).

Скачанные источники требуют ручного просмотра на пропущенные фрукты, особенно
груши в наборе Kaggle, спорные рамки и несовпадение с правилами разметки хакатона.
Удалите неподходящую запись из манифеста перед объединением. Проверка слияния
останавливается при одинаковых декодированных кадрах, чтобы запись можно
было удалить осознанно. Доступ к данным и весам предоставляйте с учётом
их лицензий. [Лицензирование Ultralytics](https://www.ultralytics.com/license).

### Roboflow 572_FRUITS_VEGETABLES — ML DataTrain

Карточка проекта указывает MIT, 6 965 изображений в разделе Images и 32
класса, включая apple, banana, pear и orange. Roboflow связывает
11 489 записей с версией 1. Доступную часть train, аугментации, происхождение
снимков и число пригодных уникальных кадров предстоит проверить по ZIP и
материалам источника.
[Карточка проекта](https://universe.roboflow.com/ml-datatrain/572_fruits_vegetables).

[На странице версии 1](https://universe.roboflow.com/ml-datatrain/572_fruits_vegetables/dataset/1) выберите
Download → YOLOv11 → Download ZIP. При запросе войдите в Roboflow.
Храните ZIP, уведомление MIT и материалы аудита вне Git. Импорт работает
с локальным экспортом, поэтому API-ключ для команд ниже не нужен.

```powershell
python -m ml.download roboflow-fruits --version 1 --archive ../goldsin-artifacts/572-fruits-vegetables-v1.zip --out ../goldsin-artifacts/fruits-review
```

Первый запуск создаёт каталог для просмотра с `audit.json`, изображениями и
пересчитанными метками. Он читает только исходный train. Классы сопоставляются
по именам в `data.yaml`. Из смешанных кадров сохраняются только рамки четырёх
целевых классов. Исключённые метки видны в `excluded_labels`. Кадры без целевых
рамок или с отсутствующей, повторной либо некорректной разметкой отклоняются.
В отчёте указаны группы имён
до суффикса `.rf.` и количество точных копий по декодированным пикселям.
Группа имени помогает найти варианты. Она может пропустить переименованные копии.

Просмотрите кандидатов вместе с рамками. Исключите пропущенные фрукты,
дублирующие рамки, нарезанные фрукты, изображения на упаковках и спорные кадры.
Отдельно проверьте смешанные кадры с меткой `oren`. Она исключается при
сопоставлении классов. Если кадр содержит неразмеченный апельсин, исключите
его из текущего импорта.
Проверьте похожие кадры и совпадения с Kaggle, Open Images и собственной
съёмкой, особенно с validation. Оставляйте один пригодный кадр на оригинал.
В материалах аудита запишите доступные сведения об авторе и источнике
кадра, причины исключений и преобразования. Сохраните авторство ML DataTrain,
ссылку на версию и уведомление MIT из экспорта.

Сохраните `fruits-approved.json` с `archive_sha256` из `audit.json`
и массивом `approved` из значений `member` только у проверенных кадров.
Пример элемента массива — `"train/images/photo_jpg.rf.example.jpg"`.
Повторный импорт сверяет SHA-256 и отклоняет точные копии и варианты одной
группы имён среди одобренных кадров. При объединении проверяются также
точные пиксельные совпадения с остальными источниками.

```powershell
python -m ml.download roboflow-fruits --version 1 --archive ../goldsin-artifacts/572-fruits-vegetables-v1.zip --approved ../goldsin-artifacts/fruits-approved.json --out ../goldsin-artifacts/fruits
python -m ml.data merge ../goldsin-artifacts/own-split.jsonl ../goldsin-artifacts/kaggle/manifest.jsonl ../goldsin-artifacts/oid/manifest.jsonl ../goldsin-artifacts/fruits/manifest.jsonl --out ../goldsin-artifacts/merged-fruits
```

Фактический ZIP Roboflow в этой проверке получить не удалось. До обучения
проверьте экспорт, происхождение кадров и итоговую статистику после аудита.

## Обучение и дообучение

Запускайте только по готовности данных. Начальный запуск использует публичные
и собственные train-кадры. Для отдельного дообучения используйте его лучшие
веса и явно ограничьте train собственной съёмкой. Выходные каталоги должны быть
новыми.

```powershell
python -m ml.train --manifest ../goldsin-artifacts/merged/manifest.jsonl --weights ../goldsin-artifacts/yolo11n.pt --out ../goldsin-artifacts/initial --device cpu --epochs 50 --batch 8 --imgsz 640 --seed 42
python -m ml.train --manifest ../goldsin-artifacts/merged/manifest.jsonl --weights ../goldsin-artifacts/initial/fit/weights/best.pt --out ../goldsin-artifacts/final --own-only --device cpu --epochs 20 --batch 8 --imgsz 640 --seed 42
```

По умолчанию используются CPU, 50 эпох, batch 8, 640 пикселей, seed 42 и 0
воркеров. Инференс фиксирован на 640 для согласованности с вебом. Ultralytics
записывает `fit/args.yaml`, `fit/results.csv`, веса `best.pt` и `last.pt`.
Рядом сохраняются версия кода, хеши входных файлов, конфигурация и отчёт
проверки. Для копии исходников без Git передайте `--code-version <SHA>`.

Для сравнения двух моделей один раз подготовьте `merged-fruits` и используйте
один checkout, окружение и устройство. На каждом этапе используйте одинаковые
гиперпараметры, манифест и порядок кадров. После каждого запуска сверяйте
хеши манифеста и образцов в `run.json`. Выходы разделены по модели и этапу.

```powershell
$artifacts = "../goldsin-artifacts"
$manifest = "$artifacts/merged-fruits/manifest.jsonl"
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
python -m ml.evaluate val --manifest ../goldsin-artifacts/merged/manifest.jsonl --weights ../goldsin-artifacts/final/fit/weights/best.pt --frozen ../goldsin-artifacts/frozen.json --out ../goldsin-artifacts/val.json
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
Проверены загрузка исходных весов, конвертация 240 кадров исходной
обучающей части Kaggle, загрузка 60 кадров Open Images и объединение с 200
искусственными кадрами. В Open Images после фильтрации получено 25 кадров
с яблоками, 5 с бананами, 7 с грушами и 25 с апельсинами. Один кадр может
содержать несколько классов. Эти объёмы не учитываются в норме собственной
съёмки. Пакетный прогон проверен на CPU с тестовой контрольной точкой.
Одна короткая эпоха обучения на искусственных изображениях проверила
путь от манифеста до сохранения best.pt. Реальная съёмка команды, финальные
веса, набор организаторов и CUDA третьего компьютера требуют отдельных проверок.
