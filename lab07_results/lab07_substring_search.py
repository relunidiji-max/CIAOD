#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнение наивного поиска, КМП, Рабина–Карпа и Бойера–Мура.

Запуск: python lab07_substring_search.py --variant 19
Требуется Python 3.10+. Графики создаются при установленном matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from pathlib import Path
from typing import Callable

Search = Callable[[str, str], tuple[list[int], int]]


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Проверяет шаблон в каждой возможной позиции. O(n*m) в худшем случае."""
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    found: list[int] = []
    comparisons = 0
    for start in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[start + j] != pattern[j]:
                break
            j += 1
        if j == m:
            found.append(start)
    return found, comparisons


def prefix_function(pattern: str) -> list[int]:
    """pi[i] — длина наибольшего собственного префикса pattern[:i+1],
    который одновременно является суффиксом этой подстроки. O(m).
    """
    pi = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """КМП: не возвращается по тексту назад; O(n+m) времени, O(m) памяти."""
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    pi = prefix_function(pattern)
    found: list[int] = []
    j = 0
    comparisons = 0
    for i in range(n):
        matched = False
        while j > 0:
            comparisons += 1
            if text[i] == pattern[j]:
                matched = True
                break
            j = pi[j - 1]
        if not matched:
            comparisons += 1
            if text[i] == pattern[j]:
                matched = True
        if matched:
            j += 1
        if j == m:
            found.append(i - m + 1)
            j = pi[j - 1]  # сохраняет возможность перекрывающихся вхождений
    return found, comparisons


def rabin_karp_search(
    text: str, pattern: str, base: int = 256, mod: int = 1_000_000_007
) -> tuple[list[int], int]:
    """Рабин–Карп с полиномиальным скользящим хешем.

    Среднее ожидаемое время O(n+m), худшее O(n*m) из-за коллизий.
    Сравнения в счётчике — только реальные посимвольные проверки окон.
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    high = pow(base, m - 1, mod)
    pattern_hash = 0
    window_hash = 0
    for i in range(m):
        pattern_hash = (pattern_hash * base + ord(pattern[i])) % mod
        window_hash = (window_hash * base + ord(text[i])) % mod

    found: list[int] = []
    comparisons = 0
    for start in range(n - m + 1):
        if pattern_hash == window_hash:
            equal = True
            for j in range(m):
                comparisons += 1
                if text[start + j] != pattern[j]:
                    equal = False
                    break
            if equal:
                found.append(start)
        if start < n - m:
            window_hash = (
                (window_hash - ord(text[start]) * high) * base
                + ord(text[start + m])
            ) % mod
    return found, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Индекс последнего вхождения каждого символа в шаблоне."""
    return {char: i for i, char in enumerate(pattern)}


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица сдвигов по эвристике хорошего суффикса (strong good suffix).

    result[j+1] — сдвиг после несовпадения в позиции j;
    result[0] — сдвиг после полного совпадения.
    """
    m = len(pattern)
    shift = [0] * (m + 1)
    border = [0] * (m + 1)
    i, j = m, m + 1
    border[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i -= 1
        j -= 1
        border[i] = j
    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Бойер–Мур с плохим символом и хорошим суффиксом.

    Сравнение идёт справа налево; при несовпадении выбирается больший
    безопасный сдвиг из двух эвристик. O(n*m) в худшем случае,
    на практике часто пропускает много позиций.
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    bad = bad_char_table(pattern)
    good = good_suffix_table(pattern)
    found: list[int] = []
    comparisons = 0
    start = 0
    while start <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[start + j]:
                break
            j -= 1
        if j < 0:
            found.append(start)
            start += max(1, good[0])
        else:
            bad_shift = j - bad.get(text[start + j], -1)
            good_shift = good[j + 1]
            start += max(1, bad_shift, good_shift)
    return found, comparisons


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон: str.find с шагом 1, поэтому учитывает перекрытия."""
    if not pattern:
        return []
    result: list[int] = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    algorithms: list[Search] = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
    cases = [
        ("aaaa", "aa"), ("abc", "abc"), ("abc", "abcd"),
        ("", "a"), ("abc", ""), ("abababab", "abab"),
        ("mississippi", "issi"), ("абракадабра", "бра"),
        ("xyzxyzxyz", "xyz"), ("aaaaaaaaab", "aaaab"),
    ]
    for text, pattern in cases:
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            actual, count = search(text, pattern)
            assert actual == expected, (search.__name__, text, pattern, actual, expected)
            assert count >= 0
    # 500 случайных случаев: малый алфавит специально создаёт перекрытия.
    rng = random.Random(2026)
    for _ in range(500):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 100)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 12)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            actual, count = search(text, pattern)
            assert actual == expected, (search.__name__, text, pattern, actual, expected)
            assert count >= 0
    # Принудительная коллизия: маленький модуль увеличивает вероятность
    # равенства хешей разных строк; итог всё равно должен совпасть с эталоном.
    collision_cases = [("abcdefghXYZabcdefgh", "XYZ"), ("abacabadabacaba", "aba")]
    for text, pattern in collision_cases:
        actual, _ = rabin_karp_search(text, pattern, base=2, mod=5)
        assert actual == reference_occurrences(text, pattern)
    print("self_check: OK (граничные случаи, перекрытия, Unicode, 500 случайных строк, коллизии)")


LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    words: list[str] = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def median_time(search: Search, text: str, pattern: str, repeats: int) -> float:
    search(text, pattern)  # прогрев не включается в замеры
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        search(text, pattern)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def run_benchmarks(seed: int, size: int, repeats: int, output: Path) -> list[dict[str, object]]:
    rng = random.Random(seed)
    algorithms: list[tuple[str, Search]] = [
        ("Наивный", naive_search), ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search), ("Бойер–Мур", boyer_moore_search),
    ]
    texts = {
        "Малый алфавит (ab)": make_small_alphabet_text(rng, size),
        "Естественно-подобный": make_natural_text(rng, size),
    }
    rows: list[dict[str, object]] = []
    for text_name, text in texts.items():
        for m in (4, 16, 64):
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            expected = reference_occurrences(sample, pattern)
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                if occurrences != expected:
                    raise AssertionError(f"Ошибка сверки: {name}, {text_name}, m={m}")
                elapsed = median_time(search, sample, pattern, repeats)
                row = {
                    "text_type": text_name, "text_length": len(sample),
                    "pattern_length": m, "algorithm": name,
                    "occurrences": len(occurrences), "comparisons": comparisons,
                    "median_seconds": elapsed,
                }
                rows.append(row)
                print(f"{text_name:24} m={m:2} | {name:12} | "
                      f"вхождений={len(occurrences):5} | сравнений={comparisons:10} | "
                      f"медиана={elapsed:.6f} с")
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "lab07_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Таблица сохранена: {csv_path}")
    make_plots(rows, output)
    return rows


def make_plots(rows: list[dict[str, object]], output: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен: CSV сохранён, графики пропущены. Установи: python -m pip install matplotlib")
        return
    for metric, ylabel, filename in [
        ("comparisons", "Число сравнений символов", "lab07_comparisons.png"),
        ("median_seconds", "Медианное время, секунды", "lab07_time.png"),
    ]:
        for text_type in ("Малый алфавит (ab)", "Естественно-подобный"):
            plt.figure(figsize=(9, 5))
            for algorithm in ("Наивный", "КМП", "Рабин–Карп", "Бойер–Мур"):
                selected = [r for r in rows if r["text_type"] == text_type and r["algorithm"] == algorithm]
                selected.sort(key=lambda r: int(r["pattern_length"]))
                plt.plot([r["pattern_length"] for r in selected],
                         [r[metric] for r in selected], marker="o", label=algorithm)
            plt.xlabel("Длина шаблона")
            plt.ylabel(ylabel)
            plt.title(f"{ylabel}: {text_type}")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            suffix = "small" if text_type.startswith("Малый") else "natural"
            path = output / f"{filename[:-4]}_{suffix}.png"
            plt.savefig(path, dpi=160)
            plt.close()
            print(f"График сохранён: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--size", type=int, default=100_000, help="длина каждого текста")
    parser.add_argument("--repeats", type=int, default=5, help="число замеров после прогрева")
    parser.add_argument("--out", type=Path, default=Path("lab07_results"), help="каталог результатов")
    args = parser.parse_args()
    if args.variant <= 0 or args.size < 100 or args.repeats < 5:
        parser.error("variant должен быть > 0, size >= 100, repeats >= 5")
    seed = 30 + args.variant
    print(f"Вариант: {args.variant}; seed: {seed}; Python: {__import__('sys').version.split()[0]}")
    self_check()
    run_benchmarks(seed, args.size, args.repeats, args.out)


if __name__ == "__main__":
    main()
