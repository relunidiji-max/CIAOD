#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием. Вариант 19, seed 49."""
from __future__ import annotations
import argparse
import csv
import random
import statistics
import string
import time
from pathlib import Path

P = 31
VARIANT = 19
SEED = 30 + VARIANT


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки, вычисленный по схеме Горнера."""
    h = 0
    for char in key:
        h = (h * P + ord(char)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Намеренно плохой хеш: учитывает только первый символ."""
    return (ord(key[0]) if key else 0) % mod


class HashTable:
    """Хеш-таблица с разрешением коллизий методом отдельных цепочек."""
    INITIAL_CAPACITY = 8

    def __init__(self, capacity: int = INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor: float = 0.75) -> None:
        if capacity <= 0:
            raise ValueError("capacity должна быть положительной")
        if max_load_factor <= 0:
            raise ValueError("max_load_factor должен быть положительным")
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        if not isinstance(key, str):
            raise TypeError("Ключ должен быть строкой")
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        index = self._bucket_index(key)
        bucket = self._buckets[index]
        for i, (old_key, _old_value) in enumerate(bucket):
            if old_key == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        for stored_key, value in self._buckets[self._bucket_index(key)]:
            if stored_key == key:
                return value
        return default

    def delete(self, key: str) -> None:
        bucket = self._buckets[self._bucket_index(key)]
        for i, (stored_key, _value) in enumerate(bucket):
            if stored_key == key:
                del bucket[i]
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        old_items = [item for bucket in self._buckets for item in bucket]
        self._buckets = [[] for _ in range(len(self._buckets) * 2)]
        for key, value in old_items:
            self._buckets[self._bucket_index(key)].append((key, value))

    def chain_lengths(self) -> list[int]:
        return [len(bucket) for bucket in self._buckets]


def check_invariants(table: HashTable) -> None:
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    count = 0
    for index, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert table._hash_fn(key, n_buckets) == index, f"Ключ {key!r} лежит не в своём бакете"
            assert key not in seen, f"Ключ {key!r} встречается дважды"
            seen.add(key)
            count += 1
    assert count == len(table) == table._size
    assert sum(table.chain_lengths()) == len(table)


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def self_check(seed: int) -> None:
    table = HashTable()
    assert len(table) == 0 and table.get("missing") is None
    table.put("a", 1)
    table.put("a", 2)
    assert len(table) == 1 and table.get("a") == 2
    table.delete("a")
    assert len(table) == 0
    try:
        table.delete("a")
    except KeyError:
        pass
    else:
        raise AssertionError("Удаление отсутствующего ключа должно вызвать KeyError")

    table = HashTable()
    rng = random.Random(seed)
    for key in random_keys(rng, 1000):
        table.put(key, rng.randint(0, 10000))
    assert len(table) == 1000 and table.load_factor <= table._max_load_factor
    check_invariants(table)

    table, reference = HashTable(), {}
    keys = random_keys(rng, 40)
    for _ in range(2000):
        key = rng.choice(keys)
        op = rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            table.put(key, value)
            reference[key] = value
        elif op < 0.8:
            assert table.get(key, -1) == reference.get(key, -1)
        elif key in reference:
            table.delete(key)
            del reference[key]
        assert len(table) == len(reference)
        check_invariants(table)
    print("Проверки корректности: OK (граничные случаи, rehash, 2000 случайных операций против dict)")


def make_histograms(seed: int, out: Path) -> dict[str, tuple[int, int, float]]:
    import matplotlib.pyplot as plt
    rng = random.Random(seed)
    keys = random_keys(rng, 2000)
    stats = {}
    for name, fn in (("poly_hash", poly_hash), ("bad_hash", bad_hash)):
        table = HashTable(capacity=512, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 1)
        check_invariants(table)
        lengths = table.chain_lengths()
        stats[name] = (max(lengths), lengths.count(0), statistics.mean(lengths))
        plt.figure(figsize=(8, 4.8))
        plt.hist(lengths, bins=range(0, max(lengths) + 2), edgecolor="black", align="left")
        plt.title(f"Распределение длин цепочек: {name}")
        plt.xlabel("Длина цепочки")
        plt.ylabel("Количество бакетов")
        plt.tight_layout()
        plt.savefig(out / f"hist_{name}.png", dpi=150)
        plt.close()
    return stats


ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096
N_PROBES = 3000
REPEATS = 5


def median_bench(fn) -> float:
    fn()  # прогрев
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def run_benchmarks(seed: int, out: Path) -> list[dict[str, float]]:
    rng = random.Random(seed)
    rows = []
    for alpha in ALPHAS:
        n = max(1, int(CAPACITY * alpha))
        keys = random_keys(rng, n)
        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        reference = {}
        for key in keys:
            table.put(key, 1)
            reference[key] = 1

        def get_table():
            for key in probes:
                table.get(key)
        def get_dict():
            for key in probes:
                reference.get(key)

        get_custom = median_bench(get_table) / N_PROBES * 1e6
        get_builtin = median_bench(get_dict) / N_PROBES * 1e6

        # Для put каждый повтор получает новую пустую структуру; набор ключей одинаков.
        values = [(key, index) for index, key in enumerate(keys)]
        def put_table():
            target = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
            for key, value in values:
                target.put(key, value)
        def put_dict():
            target = {}
            for key, value in values:
                target[key] = value
        put_custom = median_bench(put_table) / n * 1e6
        put_builtin = median_bench(put_dict) / n * 1e6
        rows.append({"alpha": alpha, "hash_get_us": get_custom, "dict_get_us": get_builtin,
                     "hash_put_us": put_custom, "dict_put_us": put_builtin})
        print(f"alpha={alpha:>4}: get HashTable={get_custom:.3f} мкс, dict={get_builtin:.3f} мкс; "
              f"put HashTable={put_custom:.3f} мкс, dict={put_builtin:.3f} мкс")

    with (out / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt
    for operation in ("get", "put"):
        plt.figure(figsize=(8, 4.8))
        plt.plot([r["alpha"] for r in rows], [r[f"hash_{operation}_us"] for r in rows], marker="o", label="Собственная HashTable")
        plt.plot([r["alpha"] for r in rows], [r[f"dict_{operation}_us"] for r in rows], marker="o", label="Встроенный dict")
        plt.xlabel("Коэффициент загрузки α")
        plt.ylabel("Время, мкс на операцию")
        plt.title(f"Зависимость времени {operation} от коэффициента загрузки")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / f"benchmark_{operation}.png", dpi=150)
        plt.close()
    return rows


def write_report(out: Path, hist_stats, rows) -> None:
    lines = [
        "# Отчёт по лабораторной работе № 8", "",
        "**Тема:** Хеш-таблица с отдельным цепочечным хешированием  ",
        "**Выполнил:** Шибасов Роман Дмитриевич, БВТ2506  ",
        "**Вариант:** 19  ", f"**Seed:** 30 + 19 = {SEED}", "",
        "## Цель работы", "Реализовать хеш-таблицу с отдельными цепочками, проверить её корректность и исследовать влияние коэффициента загрузки и качества хеш-функции на производительность.", "",
        "## Реализация", "Реализованы полиномиальная хеш-функция, операции `put`, `get`, `delete`, `__len__`, коэффициент загрузки α и увеличение числа бакетов вдвое при α > 0,75. Коллизии разрешаются хранением нескольких пар ключ–значение в списке соответствующего бакета.", "",
        "## Проверка корректности", "Проверены обновление существующего ключа, чтение отсутствующего ключа, удаление, исключение `KeyError`, перераспределение при rehash, инварианты и 2000 случайных операций со сравнением результата с `dict`. Результат: все проверки пройдены.", "",
        "## Эксперимент с хеш-функциями", "Для 2000 одинаковых случайных ключей и 512 бакетов сравнивались полиномиальная функция и функция по первому символу.", "",
        "| Функция | Максимальная цепочка | Пустых бакетов | Средняя длина цепочки |", "|---|---:|---:|---:|"
    ]
    for name, (maximum, empty, average) in hist_stats.items():
        lines.append(f"| {name} | {maximum} | {empty} | {average:.3f} |")
    lines += ["", "Гистограммы сохранены в `hist_poly_hash.png` и `hist_bad_hash.png`. Полиномиальная функция учитывает все символы строки и обычно распределяет ключи равномернее. Плохая функция учитывает только первый символ, поэтому ключи с одинаковой первой буквой неизбежно попадают в одну цепочку.", "",
              "## Бенчмарк", "Время измерялось через `time.perf_counter()`: один прогрев, пять измеряемых повторов, в качестве результата использовалась медиана. Время приведено в микросекундах на одну операцию.", "",
              "| α | get HashTable | get dict | put HashTable | put dict |", "|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['alpha']} | {r['hash_get_us']:.3f} | {r['dict_get_us']:.3f} | {r['hash_put_us']:.3f} | {r['dict_put_us']:.3f} |")
    lines += ["", "Графики сохранены в `benchmark_get.png` и `benchmark_put.png`. Фактические значения зависят от компьютера, версии Python и фоновой нагрузки; для сдачи следует запускать программу на своём компьютере и использовать полученные там измерения.", "",
              "## Вывод", "В ходе работы реализована хеш-таблица с отдельными цепочками. При небольшом коэффициенте загрузки цепочки обычно короткие, поэтому операции выполняются быстро. При увеличении α в среднем возрастает длина цепочек и количество сравнений ключей. Rehash увеличивает число бакетов и помогает удерживать коэффициент загрузки около заданного порога. Качество хеш-функции существенно влияет на распределение ключей: функция по первому символу создаёт длинные цепочки и ухудшает производительность. Встроенный `dict` обычно быстрее учебной реализации, поскольку оптимизирован внутри интерпретатора.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, default=VARIANT)
    parser.add_argument("--output", default="lab08_results")
    args = parser.parse_args()
    if args.variant != VARIANT:
        raise SystemExit(f"Этот файл подготовлен для варианта {VARIANT}; получен вариант {args.variant}")
    seed = 30 + args.variant
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    self_check(seed)
    hist_stats = make_histograms(seed, out)
    print("\nСтатистика цепочек:")
    for name, values in hist_stats.items():
        print(f"{name}: max={values[0]}, пустых={values[1]}, средняя длина={values[2]:.3f}")
    print("\nБенчмарк (мкс/операция):")
    rows = run_benchmarks(seed, out)
    write_report(out, hist_stats, rows)
    print(f"\nГотово. Отчёт, CSV и графики находятся в папке: {out.resolve()}")

if __name__ == "__main__":
    main()
