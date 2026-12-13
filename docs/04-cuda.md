# CUDA-сборка: что может пойти не так

## TL;DR для твоей машины

Драйвер **615.71.09** поддерживает CUDA 13.x — значит подойдут и новые талчейны.
Если `./q4 build` упадёт — не мучайся: `./q4 build prebuilt` скачает готовый бинарник.

```bash
./q4 build            # свой, с автотюнером (лучше)
./q4 build prebuilt   # готовый, без автотюнера (запасной)
```

## Что нужно на машине

| Компонент | Версия | Проверка |
|---|---|---|
| Драйвер NVIDIA | ≥ 550 | `nvidia-smi` |
| CUDA toolkit | 12.x или 13.x | `nvcc --version` |
| gcc | ≤ 12 для CUDA 12.0–12.3 | `gcc --version` |
| CMake | ≥ 3.28 | `cmake --version` |

Проверить свой кит одной командой:
```bash
nvcc --version && ls /usr/local/cuda/nvvm/bin/cicc
```
Если `cicc` на месте — сборка пройдёт (это то, чего не хватало мне в песочнице).

## Ошибка 1: `unsupported GNU version`

Симптом:
```
#error -- unsupported GNU version! gcc versions later than 12 are not supported!
```

Причина: старый CUDA-тулчейн не знает новый gcc. На Ubuntu 24.04 по умолчанию gcc 13.

Решение (уже заложено в `scripts/build.sh`):
```bash
# ставим gcc-12 и указываем его хостовым компилятором для nvcc
sudo apt install gcc-12 g++-12
CC=gcc-12 CXX=g++-12 cmake -B build-cuda -S engine \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12
```

Крайняя мера — `-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler"`, но это
может дать нестабильный бинарник. Лучше поставить CUDA 12.4+.

## Ошибка 2: `cicc: not found`

Симптом:
```
sh: 1: cicc: not found
```

Причина: установлен только `nvcc`, но нет самого CUDA toolkit (cicc — его
внутренний компилятор PTX). Обычно это «CUDA из репозитория Ubuntu» или
битая установка.

**Именно на это я наткнулся в своей песочнице** — поэтому CUDA-сборку
здесь проверить не смог.

Решение:
```bash
# проверь, что toolkit полный
ls /usr/local/cuda/bin/ | head        # должно быть много утилит
ls /usr/local/cuda/nvvm/bin/          # должен быть cicc

# если нет — ставим официальный toolkit
wget https://developer.download.nvidia.com/compute/cuda/12.6.0/local_installers/cuda_12.6.0_560.28.03_linux.run
sudo sh cuda_12.6.0_560.28.03_linux.run --toolkit --silent --override
```

## Ошибка 3: не хватает VRAM при старте

Симптом: `CUDA error: out of memory` сразу после загрузки модели.

Причина: слишком мало слоёв вынесено в CPU.

Решение:
```bash
./q4 run --n-cpu-moe 26     # больше слоёв в RAM
# или сразу диагностика:
./q4 doctor
```

Авто-тюнер (`q4_autotune`) должен этого не допускать, но если VRAM занята
другим приложением (браузер, игра) — свободы меньше.

## Ошибка 4: сборка идёт вечность

Причина: по умолчанию llama.cpp собирает под все архитектуры.
В `scripts/build.sh` стоит `-DCMAKE_CUDA_ARCHITECTURES=89` — только Ada.
Это сокращает сборку в несколько раз.

## Проверка, что CUDA реально работает

```bash
./bin/linux-cuda/llama-server --list-devices
# должно показать: CUDA0: NVIDIA GeForce RTX 4060 (8188 MiB, ...)
```

Если показывает `(none)` — бинарник собран без CUDA или не видит драйвер.
