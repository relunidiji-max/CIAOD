"""
Лабораторная работа №5. Бинарное дерево поиска (BST).
Вариант 19: seed = 30 + 19 = 49.

Запуск:
    python lab05_bst_variant19.py

Используются только стандартные библиотеки Python.
"""

from collections import deque
from statistics import median
from random import Random
from time import perf_counter


class Node:
    """Узел бинарного дерева поиска."""

    def __init__(self, key):
        self.key = key
        self.left = None
        self.right = None


class BST:
    """Бинарное дерево поиска без хранения повторяющихся ключей."""

    def __init__(self):
        self.root = None

    def insert(self, key):
        """Добавляет ключ. Повторяющийся ключ второй раз не добавляется."""
        if self.root is None:
            self.root = Node(key)
            return

        current = self.root
        while True:
            if key == current.key:
                return
            if key < current.key:
                if current.left is None:
                    current.left = Node(key)
                    return
                current = current.left
            else:
                if current.right is None:
                    current.right = Node(key)
                    return
                current = current.right

    def search(self, key):
        """Возвращает True, если ключ найден, иначе False."""
        current = self.root
        while current is not None:
            if key == current.key:
                return True
            if key < current.key:
                current = current.left
            else:
                current = current.right
        return False

    def _min_node(self, node):
        """Находит узел с минимальным ключом в данном поддереве."""
        current = node
        while current.left is not None:
            current = current.left
        return current

    def _delete(self, node, key):
        """Рекурсивно удаляет ключ из поддерева и возвращает его новый корень."""
        if node is None:
            return None

        if key < node.key:
            node.left = self._delete(node.left, key)
        elif key > node.key:
            node.right = self._delete(node.right, key)
        else:
            # Случай 1: нет левого ребёнка (лист или только правый ребёнок).
            if node.left is None:
                return node.right

            # Случай 2: нет правого ребёнка (только левый ребёнок).
            if node.right is None:
                return node.left

            # Случай 3: два ребёнка.
            # Берём преемника — минимум правого поддерева.
            successor = self._min_node(node.right)
            node.key = successor.key
            # Удаляем старую копию преемника из правого поддерева.
            node.right = self._delete(node.right, successor.key)

        return node

    def delete(self, key):
        """Удаляет ключ, если он присутствует в дереве."""
        self.root = self._delete(self.root, key)

    def in_order(self):
        """Левое поддерево -> узел -> правое поддерево."""
        result = []

        def visit(node):
            if node is not None:
                visit(node.left)
                result.append(node.key)
                visit(node.right)

        visit(self.root)
        return result

    def pre_order(self):
        """Узел -> левое поддерево -> правое поддерево."""
        result = []

        def visit(node):
            if node is not None:
                result.append(node.key)
                visit(node.left)
                visit(node.right)

        visit(self.root)
        return result

    def post_order(self):
        """Левое поддерево -> правое поддерево -> узел."""
        result = []

        def visit(node):
            if node is not None:
                visit(node.left)
                visit(node.right)
                result.append(node.key)

        visit(self.root)
        return result

    def level_order(self):
        """Обход по уровням с использованием очереди deque."""
        if self.root is None:
            return []

        result = []
        queue = deque([self.root])

        while queue:
            node = queue.popleft()
            result.append(node.key)

            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)

        return result

    def height(self):
        """Высота в узлах: пустое дерево = 0, один узел = 1."""

        def get_height(node):
            if node is None:
                return 0
            return 1 + max(get_height(node.left), get_height(node.right))

        return get_height(self.root)

    def count_nodes(self):
        """Возвращает количество узлов дерева."""

        def count(node):
            if node is None:
                return 0
            return 1 + count(node.left) + count(node.right)

        return count(self.root)

    def is_valid(self):
        """Проверяет строгий инвариант BST через in-order-обход."""
        ordered = self.in_order()
        return all(ordered[i] < ordered[i + 1]
                   for i in range(len(ordered) - 1))


def test_delete_cases():
    """Проверяет удаление листа, узла с одним и с двумя детьми."""
    # Удаление листа: 3 — лист.
    tree = BST()
    for value in (5, 3, 7):
        tree.insert(value)
    tree.delete(3)
    assert tree.in_order() == [5, 7]

    # Удаление узла с одним ребёнком: у 3 есть ребёнок 2.
    tree = BST()
    for value in (5, 3, 7, 2):
        tree.insert(value)
    tree.delete(3)
    assert tree.in_order() == [2, 5, 7]

    # Удаление узла с двумя детьми: у 5 есть дети 3 и 7.
    tree = BST()
    for value in (5, 3, 7, 2, 4, 6, 8):
        tree.insert(value)
    tree.delete(5)
    assert tree.in_order() == [2, 3, 4, 6, 7, 8]

    # Удаление корня и удаление отсутствующего ключа.
    tree.delete(100)
    assert tree.is_valid()
    print("Тесты трёх случаев удаления: ПРОЙДЕНЫ")


def verify_against_set(seed=49, operations_count=3000):
    """Сверяет случайные insert/search/delete с эталонным множеством set."""
    rng = Random(seed)
    tree = BST()
    reference = set()

    for _ in range(operations_count):
        operation = rng.choice(("insert", "search", "delete"))
        key = rng.randint(-500, 500)

        if operation == "insert":
            tree.insert(key)
            reference.add(key)
        elif operation == "delete":
            tree.delete(key)
            reference.discard(key)
        else:
            assert tree.search(key) == (key in reference)

        # После каждой команды проверяем порядок и состав дерева.
        assert tree.is_valid()
        assert tree.in_order() == sorted(reference)
        assert tree.count_nodes() == len(reference)

    print(
        f"Сверка с set/sorted: ПРОЙДЕНА "
        f"({operations_count} случайных операций, seed={seed})"
    )


def demonstrate_tree():
    """Показывает основные операции на небольшом понятном примере."""
    tree = BST()
    values = [50, 30, 70, 20, 40, 60, 80]

    for value in values:
        tree.insert(value)

    print("\nДЕМОНСТРАЦИЯ BST")
    print("Добавленные ключи:", values)
    print("In-order:   ", tree.in_order())
    print("Pre-order:  ", tree.pre_order())
    print("Post-order: ", tree.post_order())
    print("Level-order:", tree.level_order())
    print("Высота:", tree.height())
    print("Количество узлов:", tree.count_nodes())
    print("Поиск 60:", tree.search(60))
    print("Поиск 99:", tree.search(99))

    tree.delete(50)
    print("После удаления корня 50:", tree.in_order())
    print("Инвариант BST соблюдён:", tree.is_valid())


def benchmark(seed=49):
    """
    Сравнивает поиск в BST и списке.
    Для каждого размера выполняется прогрев и 7 измерений.
    Сравнивается медиана времени одного полного набора запросов.
    """
    rng = Random(seed)
    sizes = (1_000, 3_000, 10_000)
    repeats = 7
    queries_count = 500

    print("\nСРАВНЕНИЕ ВРЕМЕНИ ПОИСКА")
    print(
        f"{'N':>8} | {'BST, мс':>12} | {'Список, мс':>12} | "
        f"{'Высота BST':>10}"
    )
    print("-" * 55)

    for size in sizes:
        values = rng.sample(range(-10_000_000, 10_000_001), size)
        tree = BST()
        for value in values:
            tree.insert(value)

        # Половина запросов существует, половина гарантированно отсутствует.
        present = rng.sample(values, queries_count // 2)
        absent = [
            20_000_001 + i for i in range(queries_count - len(present))
        ]
        queries = present + absent
        rng.shuffle(queries)

        # Список и дерево уже построены: измеряем только поиск.
        data_list = values

        def measure_search(container, is_tree):
            start = perf_counter()
            for query in queries:
                if is_tree:
                    container.search(query)
                else:
                    query in container
            return (perf_counter() - start) * 1000

        # Прогрев — первый запуск не включаем в итоговые измерения.
        measure_search(tree, True)
        measure_search(data_list, False)

        bst_times = [
            measure_search(tree, True) for _ in range(repeats)
        ]
        list_times = [
            measure_search(data_list, False) for _ in range(repeats)
        ]

        print(
            f"{size:8d} | {median(bst_times):12.4f} | "
            f"{median(list_times):12.4f} | {tree.height():10d}"
        )


def main():
    print("ЛАБОРАТОРНАЯ РАБОТА №5 — BST")
    print("Вариант: 19; seed:", 30 + 19)

    demonstrate_tree()
    test_delete_cases()
    verify_against_set(seed=49, operations_count=3000)
    benchmark(seed=49)

    print("\nВсе проверки завершены.")
    print("Примечание: время зависит от компьютера и текущей нагрузки.")


if __name__ == "__main__":
    main()
