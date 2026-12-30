import datetime
import queue
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import gui

sys.dont_write_bytecode = True

folder = (
    gui.BASE
    / "test_artifacts"
    / ("gui_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
)
folder.mkdir(parents=True)
source = folder / "запись собеседования.mp4"
source.write_bytes(b"fixture")
destination = folder / "результат"
destination.mkdir()
old = destination / f"{source.stem}_gigaam_transcript.txt"
old.write_text("Previous output", encoding="utf-8")
fake = folder / "fake_backend.py"
fake.write_text(
    """import json,sys
from pathlib import Path
a=sys.argv
run=Path(a[a.index('--run-dir')+1]);run.mkdir(parents=True)
data={'metadata':{'input':a[1]},'words':[]}
(run/'transcript.json').write_text(json.dumps(data),encoding='utf-8')
(run/'transcript.txt').write_text(
    '[00:00:00.000 - 00:00:01.000]\\tHello\\n', encoding='utf-8'
)
(run/'text.txt').write_text('Hello',encoding='utf-8')
print('GigaAM: 1/1 chunks')
""",
    encoding="utf-8",
)
app = gui.App.__new__(gui.App)
app.events = queue.Queue()
app.cancel = threading.Event()
app.process = None
original_popen = subprocess.Popen


def launch(command, **kwargs):
    command = list(command)
    command[3] = str(fake)
    return original_popen(command, **kwargs)


with patch.object(gui.subprocess, "Popen", side_effect=launch):
    app.worker(
        Path(sys.executable),
        source,
        destination,
        0,
        ("gigaam", "whisper"),
        gui.OUTPUT_FILES,
    )
messages = list(app.events.queue)
assert ("done", "Готово. Результаты сохранены.") in messages, messages
assert old.read_text(encoding="utf-8") == "Previous output"
assert len(list(destination.glob("*.txt"))) == 5
assert len(list(destination.glob("*.json"))) == 2
assert (destination / f"{source.stem}_gigaam_1_transcript.txt").exists()
run = folder / "export_fixture"
run.mkdir()
for name in gui.OUTPUT_FILES:
    (run / name).write_text("fixture", encoding="utf-8")
default_destination = folder / "default_exports"
default_destination.mkdir()
gui.export_results(run, source, default_destination, "gigaam")
assert [p.name for p in default_destination.iterdir()] == [
    f"{source.stem}_gigaam_transcript.txt"
]
selected_destination = folder / "selected_exports"
selected_destination.mkdir()
gui.export_results(
    run,
    source,
    selected_destination,
    "gigaam",
    ("text.txt", "transcript.json"),
)
assert len(list(selected_destination.iterdir())) == 2
assert not (
    selected_destination / f"{source.stem}_gigaam_transcript.txt"
).exists()
process = original_popen(
    [sys.executable, "-B", "-c", "import time;time.sleep(30)"],
    creationflags=subprocess.CREATE_NO_WINDOW,
)
gui.App.terminate(process)
process.wait(timeout=5)
assert process.returncode != 0
print(
    "PASS: both backends, Unicode paths, exports, "
    "existing-file protection, process cancellation"
)
