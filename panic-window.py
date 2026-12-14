#!/usr/bin/env python3
# ============================================================================
#  panic-window.py — окно аварийного стопа с кнопкой
#
#  Отличия от panic-gui.sh:
#    • окно НЕ закрывается после нажатия — кнопка многоразовая
#    • всегда показывает состояние карты (питание, температура, вентилятор)
#    • кнопка большая и красная — трудно промахнуться
#    • работает всегда поверх других окон (не теряется под браузером)
#
#  Закрывается только крестиком или Alt+F4.
#
#  Запуск:  ./panic-window.py
# ============================================================================
import os
import signal
import subprocess
import sys
import threading
import time
import glob

import tkinter as tk
from tkinter import font as tkfont

HERE = os.path.dirname(os.path.abspath(__file__))
PANIC = os.path.join(HERE, "panic.sh")

# процессы, которые считаем своими (те же, что в panic.sh)
PATTERNS = (
    "llama-server", "llama-cli", "llama-bench",
    "llama-perplexity", "llama-embedding", "gpu-burn", "glxgears",
)


def find_hwmon():
    """hwmon именно от amdgpu (у Intel/i915 свой)."""
    for h in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*"):
        try:
            if open(os.path.join(h, "name")).read().strip() == "amdgpu":
                return h
        except OSError:
            continue
    return None


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def gpu_state():
    """(мощность Вт, temp, junction, fan) или None, если карты нет."""
    hw = find_hwmon()
    if not hw:
        return None
    p = read_int(os.path.join(hw, "power1_average"))
    t = read_int(os.path.join(hw, "temp1_input"))
    tj = read_int(os.path.join(hw, "temp2_input"))
    fan = read_int(os.path.join(hw, "fan1_input"))
    return (
        p // 1_000_000 if p else 0,
        t // 1000 if t else 0,
        tj // 1000 if tj else 0,
        fan or 0,
    )


def running():
    """Список (pid, cmdline) своих процессов."""
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "ignore")
        except OSError:
            continue
        if "panic" in cmd.lower():
            continue
        if any(p in cmd for p in PATTERNS):
            out.append((int(pid), cmd.strip()))
    return out


class PanicWindow:
    def __init__(self, root):
        self.root = root
        self.busy = False

        root.title("СТОП GPU — аварийный")
        root.geometry("560x560")
        root.minsize(480, 460)
        root.configure(bg="#1e1e1e")
        # всегда сверху, чтобы не потерять под другими окнами
        try:
            root.attributes("-topmost", True)
        except tk.TclError:
            pass

        # --- заголовок ---
        head = tk.Label(
            root, text="АВАРИЙНЫЙ СТОП ВИДЕОКАРТЫ",
            bg="#1e1e1e", fg="#e6e6e6",
            font=tkfont.Font(family="Sans", size=14, weight="bold"),
        )
        head.pack(pady=(16, 4))

        # --- большая красная кнопка ---
        self.btn = tk.Button(
            root, text="СТОП\nнажми, если шумит",
            command=self.on_stop,
            bg="#c62828", fg="white",
            activebackground="#e53935", activeforeground="white",
            relief="flat", bd=0, cursor="hand2",
            font=tkfont.Font(family="Sans", size=20, weight="bold"),
            height=3,
        )
        self.btn.pack(fill="x", padx=24, pady=12)

        # --- состояние карты ---
        self.status = tk.Label(
            root, text="проверяю...",
            bg="#1e1e1e", fg="#9ccc65",
            font=tkfont.Font(family="Mono", size=11),
            justify="left",
        )
        self.status.pack(pady=(2, 8))

        # --- лог ---
        frame = tk.Frame(root, bg="#1e1e1e")
        frame.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        self.log = tk.Text(
            frame, bg="#121212", fg="#d0d0d0",
            font=tkfont.Font(family="Mono", size=9),
            relief="flat", bd=0, wrap="word", state="disabled",
            insertbackground="white",
        )
        self.log.pack(side="left", fill="both", expand=True)
        sb = tk.Scrollbar(frame, command=self.log.yview)
        sb.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=sb.set)

        self.write("Готов. Кнопку можно жать сколько угодно раз.")

        self.tick()          # обновление статуса

    # ------------------------------------------------------------------
    def write(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def tick(self):
        """Раз в секунду: статус карты + число процессов."""
        st = gpu_state()
        procs = running()

        if st:
            p, t, tj, fan = st
            if p <= 40:
                colour, word = "#9ccc65", "покой"
            elif p <= 120:
                colour, word = "#ffd54f", "работа"
            else:
                colour, word = "#ef5350", "НАГРУЗКА"
            txt = (f"карта: {p:3d} W   {t}C / junction {tj}C   вентилятор {fan} об/мин\n"
                   f"состояние: {word}   ·   процессов: {len(procs)}")
            self.status.configure(text=txt, fg=colour)
        else:
            txt = f"карта: не найдена (amdgpu)\nпроцессов: {len(procs)}"
            self.status.configure(text=txt, fg="#90a4ae")

        self.root.after(1000, self.tick)

    def on_stop(self):
        if self.busy:
            return
        self.busy = True
        self.btn.configure(state="disabled", text="останавливаю...", bg="#6d4c41")
        self.write("\n--- нажата кнопка СТОП ---")
        threading.Thread(target=self._stop_worker, daemon=True).start()

    def _stop_worker(self):
        # сначала гаснет само, потом мягкий TERM, потом KILL — как в panic.sh
        try:
            if os.access(PANIC, os.X_OK):
                r = subprocess.run(
                    [PANIC], capture_output=True, text=True, timeout=30, cwd=HERE
                )
                out = (r.stdout or "").strip()
                if out:
                    self.root.after(0, lambda: self.write(out))
            else:
                self._kill_direct()
        except subprocess.TimeoutExpired:
            self.root.after(0, lambda: self.write("[!] panic.sh не ответил за 30 с"))
            self._kill_direct()
        except Exception as exc:                     # noqa: BLE001
            self.root.after(0, lambda: self.write(f"[!] {exc}"))
            self._kill_direct()

        time.sleep(0.4)
        self.root.after(0, self._reset_button)

    def _kill_direct(self):
        """Резерв, если panic.sh недоступен."""
        for pat in PATTERNS:
            subprocess.run(["pkill", "-TERM", "-f", pat],
                           capture_output=True)
        time.sleep(2)
        for pat in PATTERNS:
            subprocess.run(["pkill", "-9", "-f", pat],
                           capture_output=True)

    def _reset_button(self):
        """Кнопка снова активна — можно жать ещё раз."""
        self.busy = False
        self.btn.configure(
            state="normal", text="СТОП\nнажми, если шумит", bg="#c62828"
        )
        left = len(running())
        st = gpu_state()
        p = st[0] if st else 0
        verdict = "всё остановлено" if left == 0 else f"осталось {left} — нужен sudo"
        self.write(f"--- готово: {verdict}, карта {p} W ---")


def main():
    root = tk.Tk()
    app = PanicWindow(root)          # noqa: F841  (держит состояние)
    # Ctrl+C в терминале не должен ломать окно
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    root.mainloop()


if __name__ == "__main__":
    main()
