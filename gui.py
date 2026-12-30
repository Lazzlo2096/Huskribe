"""Desktop launcher for the local v4 transcription pipeline."""

import datetime
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from project_config import configure_runtime, load_config

sys.dont_write_bytecode = True

BASE = Path(__file__).resolve().parent
MODELS = {
    "GigaAM v3": ("gigaam",),
    "Whisper Large-v3": ("whisper",),
    "Обе модели": ("gigaam", "whisper"),
}
OUTPUT_FILES = ("transcript.txt", "text.txt", "transcript.json")
DEFAULT_OUTPUT_FILES = ("transcript.txt",)


def runtime_environment():
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONIOENCODING="utf-8",
    )
    packages = configure_runtime()
    if packages:
        env["PYTHONPATH"] = packages + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
    return env


def export_results(
    run, source, destination, backend, selected_files=DEFAULT_OUTPUT_FILES
):
    """Exclusive creation protects earlier transcripts with the same name."""
    outputs = []
    for name in selected_files:
        if name not in OUTPUT_FILES:
            raise ValueError(f"Unknown output format: {name}")
        target = destination / f"{source.stem}_{backend}_{name}"
        index = 1
        while True:
            try:
                with target.open("xb") as output:
                    output.write((run / name).read_bytes())
                break
            except FileExistsError:
                target = (
                    destination / f"{source.stem}_{backend}_{index}_{name}"
                )
                index += 1
        outputs.append(target)
    return outputs


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.process = None
        self.running = False
        self.last_destination = None
        self.source = tk.StringVar()
        self.destination = tk.StringVar()
        self.model = tk.StringVar(value="GigaAM v3")
        self.limit = tk.StringVar(value="0")
        self.output_choices = {
            name: tk.BooleanVar(value=name in DEFAULT_OUTPUT_FILES)
            for name in OUTPUT_FILES
        }
        self.status = tk.StringVar(value="Выберите аудио или видео.")
        root.title("Транскрибация • GigaAM / Whisper")
        root.geometry("940x660")
        root.minsize(760, 540)
        root.configure(bg="#f3f5f8")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f3f5f8")
        style.configure("TLabel", background="#f3f5f8", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 7))
        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure(
            "Accent.TButton", background="#2563eb", foreground="white"
        )
        body = ttk.Frame(root, padding=24)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(10, weight=1)
        ttk.Label(
            body, text="Транскрибация записи", style="Title.TLabel"
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(
            body,
            text=("Локальное распознавание • текст и временные метки"
                  " • без спикеров"),
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 20))
        self.controls = []
        for row, label, variable, action in [
            (2, "Аудио / видео", self.source, self.choose_source),
            (3, "Папка результата", self.destination, self.choose_destination),
        ]:
            ttk.Label(body, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 12), pady=6
            )
            entry = ttk.Entry(
                body, textvariable=variable, font=("Segoe UI", 10)
            )
            entry.grid(row=row, column=1, sticky="ew", pady=6)
            button = ttk.Button(body, text="Выбрать…", command=action)
            button.grid(row=row, column=2, padx=(10, 0), pady=6)
            self.controls.extend([entry, button])
        ttk.Label(body, text="Модель").grid(
            row=4, column=0, sticky="w", pady=6
        )
        combo = ttk.Combobox(
            body,
            textvariable=self.model,
            values=list(MODELS),
            state="readonly",
        )
        combo.grid(row=4, column=1, sticky="ew", pady=6)
        self.combo = combo
        ttk.Label(body, text="Первые N секунд").grid(
            row=5, column=0, sticky="w", pady=6
        )
        limit = ttk.Entry(body, textvariable=self.limit, width=14)
        limit.grid(row=5, column=1, sticky="w", pady=6)
        self.controls.append(limit)
        ttk.Label(
            body, text="0 — весь файл. Например, 300 — первые 5 минут."
        ).grid(row=6, column=1, sticky="w")
        ttk.Label(body, text="Сохранять файлы").grid(
            row=7, column=0, sticky="w", pady=(12, 0)
        )
        formats = ttk.Frame(body)
        formats.grid(row=7, column=1, columnspan=2, sticky="w", pady=(12, 0))
        for name, choice in self.output_choices.items():
            checkbox = ttk.Checkbutton(formats, text=name, variable=choice)
            checkbox.pack(side="left", padx=(0, 16))
            self.controls.append(checkbox)
        bar = ttk.Frame(body)
        bar.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(18, 12))
        self.start_button = ttk.Button(
            bar,
            text="Начать транскрибацию",
            style="Accent.TButton",
            command=self.start,
        )
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            bar, text="Остановить", command=self.stop, state="disabled"
        )
        self.stop_button.pack(side="left", padx=10)
        ttk.Button(
            bar, text="Открыть папку результата", command=self.open_destination
        ).pack(side="right")
        ttk.Label(body, textvariable=self.status, wraplength=820).grid(
            row=9, column=0, columnspan=3, sticky="w", pady=(0, 8)
        )
        self.log = ScrolledText(
            body,
            wrap="word",
            font=("Consolas", 10),
            bg="#111827",
            fg="#e5e7eb",
            insertbackground="white",
            relief="flat",
            padx=12,
            pady=12,
            state="disabled",
        )
        self.log.grid(row=10, column=0, columnspan=3, sticky="nsew")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def choose_source(self):
        name = filedialog.askopenfilename(
            title="Выберите аудио или видео",
            filetypes=[
                (
                    "Аудио и видео",
                    ("*.mp4 *.mkv *.mov *.webm *.avi "
                     "*.wav *.mp3 *.m4a *.flac *.ogg"),
                ),
                ("Все файлы", "*.*"),
            ],
        )
        if name:
            self.source.set(name)
            self.destination.set(str(Path(name).parent))

    def choose_destination(self):
        name = filedialog.askdirectory(
            title="Папка результата",
            initialdir=self.destination.get() or str(BASE),
        )
        if name:
            self.destination.set(name)

    def append(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self):
        try:
            source = Path(self.source.get().strip()).resolve(strict=True)
            if not source.is_file():
                raise ValueError("Выберите файл аудио или видео.")
            destination = Path(
                self.destination.get().strip() or source.parent
            ).resolve()
            seconds = float(self.limit.get().strip().replace(",", "."))
            if not 0 <= seconds < float("inf"):
                raise ValueError(
                    "Длительность должна быть неотрицательным числом."
                )
            config = load_config()
            python = (BASE / config["python"]).resolve(strict=True)
            models = MODELS[self.model.get()]
            selected_files = tuple(
                name
                for name, choice in self.output_choices.items()
                if choice.get()
            )
            if not selected_files:
                raise ValueError("Выберите хотя бы один файл для сохранения.")
            for backend in models:
                key = (
                    "whisper_model"
                    if backend == "whisper"
                    else "gigaam_models"
                )
                if not (BASE / config[key]).exists():
                    raise ValueError(f"Не найдена модель: {backend}")
            destination.mkdir(parents=True, exist_ok=True)
        except (ValueError, OSError, KeyError, TypeError) as error:
            messagebox.showerror("Не удалось начать", str(error))
            return
        self.last_destination = destination
        self.cancel.clear()
        self.running = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        for widget in self.controls:
            widget.configure(state="disabled")
        self.combo.configure(state="disabled")
        self.status.set("Подготовка…")
        self.append(f"Файл: {source}\nРезультат: {destination}")
        threading.Thread(
            target=self.worker,
            args=(
                python,
                source,
                destination,
                seconds,
                models,
                selected_files,
            ),
            daemon=True,
        ).start()

    def worker(
        self,
        python,
        source,
        destination,
        seconds,
        models,
        selected_files=DEFAULT_OUTPUT_FILES,
    ):
        job = (
            BASE
            / "runs"
            / ("gui_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        )
        completed, failures = [], []
        try:
            job.mkdir(parents=True)
            env = runtime_environment()
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            with (job / "gui.log").open("w", encoding="utf-8") as log:
                for backend in models:
                    if self.cancel.is_set():
                        break
                    run = job / backend
                    self.events.put(("status", f"Обработка: {backend}"))
                    command = [
                        str(python),
                        "-B",
                        "-u",
                        str(BASE / "transcribe.py"),
                        str(source),
                        "--backend",
                        backend,
                        "--limit-seconds",
                        str(seconds),
                        "--run-dir",
                        str(run),
                    ]
                    with (job / f"{backend}.log").open(
                        "w", encoding="utf-8"
                    ) as backend_log:
                        process = subprocess.Popen(
                            command,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            env=env,
                            creationflags=flags,
                        )
                        self.process = process
                        # Cancellation can arrive before publication.
                        if self.cancel.is_set():
                            self.terminate(process)
                        for raw in process.stdout:
                            backend_log.write(raw)
                            backend_log.flush()
                            log.write(raw)
                            log.flush()
                            line = raw.rstrip()
                            self.events.put(("log", line))
                            match = re.search(
                                r"Whisper: ([\d.]+)s / ([\d.]+)s", line
                            )
                            if match and float(match[2]):
                                pct = min(
                                    100,
                                    100 * float(match[1]) / float(match[2]),
                                )
                                self.events.put(
                                    ("status", f"Whisper: {pct:.1f}% аудио")
                                )
                            match = re.search(
                                r"GigaAM: (\d+)/(\d+) chunks", line
                            )
                            if match:
                                self.events.put(
                                    (
                                        "status",
                                        f"GigaAM: {match[1]}/{match[2]}",
                                    )
                                )
                        code = process.wait()
                        self.process = None
                    if self.cancel.is_set():
                        break
                    if code:
                        failures.append(backend)
                        self.events.put(
                            (
                                "log",
                                (f"Ошибка {backend}. "
                                 f"Журнал: {job / backend}.log"),
                            )
                        )
                        continue
                    data = json.loads(
                        (run / "transcript.json").read_text(encoding="utf-8")
                    )
                    if Path(data["metadata"]["input"]).resolve() != source:
                        raise ValueError(
                            "Результат относится к другому входному файлу."
                        )
                    outputs = export_results(
                        run, source, destination, backend, selected_files
                    )
                    completed.extend(str(p) for p in outputs)
                    self.events.put(
                        (
                            "log",
                            "Сохранено:\n"
                            + "\n".join(str(p) for p in outputs),
                        )
                    )
            summary = {
                "input": str(source),
                "cancelled": self.cancel.is_set(),
                "failed_models": failures,
                "selected_files": list(selected_files),
                "output_files": completed,
            }
            (job / "gui_result.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            message = (
                "Остановлено. Промежуточные файлы сохранены."
                if self.cancel.is_set()
                else (
                    "Завершено с ошибками. См. журнал."
                    if failures
                    else "Готово. Результаты сохранены."
                )
            )
            self.events.put(("done", message))
        except Exception as error:  # noqa: BLE001
            self.events.put(("log", f"Ошибка: {error}"))
            self.events.put(("done", f"Ошибка: {error}"))
        finally:
            self.process = None

    @staticmethod
    def terminate(process):
        if process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            process.terminate()

    def stop(self):
        self.cancel.set()
        self.status.set("Остановка…")
        self.stop_button.configure(state="disabled")
        process = self.process
        if process:
            threading.Thread(
                target=self.terminate, args=(process,), daemon=True
            ).start()

    def poll(self):
        for _ in range(200):
            try:
                kind, text = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.append(text)
            else:
                self.status.set(text)
                if kind == "done":
                    self.running = False
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    for widget in self.controls:
                        widget.configure(state="normal")
                    self.combo.configure(state="readonly")
                    self.append(text)
        self.root.after(100, self.poll)

    def open_destination(self):
        path = self.last_destination or Path(self.destination.get() or BASE)
        if path.is_dir():
            os.startfile(str(path))

    def close(self):
        if self.running:
            if not messagebox.askyesno(
                "Обработка идёт", "Остановить обработку и закрыть окно?"
            ):
                return
            self.stop()
            self.root.after(150, self.close_when_stopped)
        else:
            self.root.destroy()

    def close_when_stopped(self):
        if self.running:
            self.root.after(150, self.close_when_stopped)
        else:
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    if "--self-test" in sys.argv:
        root.update()
        assert app.model.get() in MODELS
        assert (
            tuple(
                name
                for name, choice in app.output_choices.items()
                if choice.get()
            )
            == DEFAULT_OUTPUT_FILES
        )
        assert str(app.start_button["state"]) == "normal"
        root.destroy()
        print("GUI startup OK")
    else:
        root.mainloop()
