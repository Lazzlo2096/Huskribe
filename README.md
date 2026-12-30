<p align="center">
  <img src="./logo.png" alt="Хаски в наушниках превращает звуковую волну в текст" width="360">
</p>

<h1 align="center">Huskribe</h1>

<p align="center"><strong>Услышал. Записал.</strong></p>

Huskribe — локальный транскрибатор аудио и видео. Название объединяет хаски и английское слово scribe — писец.

## Возможности

- Извлечение звука из аудио и видео с помощью FFmpeg.
- Определение участков речи и пауз с помощью Silero VAD.
- Распознавание русской речи с помощью GigaAM или Whisper.
- Сохранение текста с временными метками, текста без меток и подробных данных в JSON.

Распознавание выполняется локально. Для работы нужны установленные модели и их зависимости.

## Как это работает

1. FFmpeg извлекает звук и преобразует его в моно, 16 кГц.
2. Silero VAD находит участки речи.
3. Выбранная модель распознаёт речь.
4. Результат сохраняется в файлы для чтения и дальнейшей обработки.

## Статус

В репозитории доступны локальный пайплайн, графический интерфейс и тесты.
## Установка на Windows

Нужны Python 3.12 и модели распознавания. Создайте виртуальное окружение и установите зависимости из корня репозитория.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

В config.json указаны пути к моделям. По умолчанию ожидаются модель Whisper в формате CTranslate2 в models/large-v3 и файлы v3_e2e_rnnt.ckpt и v3_e2e_rnnt_tokenizer.model в models/gigaam-v3. Для других путей скопируйте config.json в config.local.json и измените значения. Локальный файл исключён из Git.

## Запуск

Для графического интерфейса откройте start.bat. В интерфейсе можно выбрать модель, папку результата и форматы экспорта.

Для запуска из PowerShell используйте run.ps1.

~~~powershell
.\run.ps1 'C:\путь\к\видео.mp4' -Backend gigaam
.\run.ps1 'C:\путь\к\аудио.wav' -Backend whisper -LimitSeconds 300
~~~

Результаты командного запуска сохраняются в runs. Среди файлов есть transcript.txt с временными метками, text.txt без меток и transcript.json с подробными данными. Для распознавания говорящих отдельные метки не создаются.

## Проверки

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_pipeline
.\.venv\Scripts\python.exe -B verify_gui.py
~~~