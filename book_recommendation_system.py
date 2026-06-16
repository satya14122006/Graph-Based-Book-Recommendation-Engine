"""
Graph-Based Book Recommendation & Library Management System
--------------------------------------------------------------
- Developed a graph-based book recommendation system using adjacency-list
  representation and hash-map indexing.
- Implemented BFS, DFS, Dijkstra's Shortest Path, and Kruskal's Minimum
  Spanning Tree for similarity-network analysis.
- Utilized Python dictionaries, heaps (heapq), queues, and stacks to achieve
  efficient graph traversal and shortest-path computation.
- Designed CSV-based persistence and modular architecture using Python
  dataclasses and object-oriented programming principles.
"""

from __future__ import annotations
import csv
import heapq
from collections import deque, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Set


# --------------------------------------------------------------------------
# Data Model
# --------------------------------------------------------------------------

@dataclass
class Book:
    book_id: str
    title: str
    author: str
    genre: str
    rating: float = 0.0

    def to_csv_row(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class Edge:
    """Represents a 'similarity' relationship between two books."""
    neighbor: str
    weight: float  # lower weight = more similar


# --------------------------------------------------------------------------
# Core Graph Structure
# --------------------------------------------------------------------------

class BookGraph:
    """
    Adjacency-list graph of books connected by similarity weights.
    Hash-map indexing (dict) gives O(1) average lookups for nodes/edges.
    """

    def __init__(self) -> None:
        self.books: Dict[str, Book] = {}                     # hash-map index
        self.adjacency: Dict[str, List[Edge]] = defaultdict(list)

    # ---------------- Node / Edge management ----------------

    def add_book(self, book: Book) -> None:
        self.books[book.book_id] = book
        self.adjacency.setdefault(book.book_id, [])

    def add_similarity(self, id1: str, id2: str, weight: float) -> None:
        if id1 not in self.books or id2 not in self.books:
            raise KeyError("Both books must exist before linking them.")
        self.adjacency[id1].append(Edge(id2, weight))
        self.adjacency[id2].append(Edge(id1, weight))

    def remove_book(self, book_id: str) -> None:
        self.books.pop(book_id, None)
        self.adjacency.pop(book_id, None)
        for neighbors in self.adjacency.values():
            neighbors[:] = [e for e in neighbors if e.neighbor != book_id]

    # ---------------- Traversal: BFS / DFS ----------------

    def bfs(self, start_id: str) -> List[str]:
        """Breadth-first traversal -> order books are 'discovered' by closeness."""
        visited: Set[str] = {start_id}
        order: List[str] = []
        queue = deque([start_id])

        while queue:
            current = queue.popleft()
            order.append(current)
            for edge in sorted(self.adjacency[current], key=lambda e: e.weight):
                if edge.neighbor not in visited:
                    visited.add(edge.neighbor)
                    queue.append(edge.neighbor)
        return order

    def dfs(self, start_id: str) -> List[str]:
        """Depth-first traversal using an explicit stack (iterative)."""
        visited: Set[str] = set()
        order: List[str] = []
        stack: List[str] = [start_id]

        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            order.append(current)
            for edge in sorted(self.adjacency[current], key=lambda e: e.weight, reverse=True):
                if edge.neighbor not in visited:
                    stack.append(edge.neighbor)
        return order

    # ---------------- Dijkstra's Shortest Path ----------------

    def shortest_path(self, source_id: str, target_id: str) -> Tuple[float, List[str]]:
        """
        Dijkstra's algorithm using a min-heap (heapq) to find the
        'most similar chain' of books connecting source -> target.
        """
        distances: Dict[str, float] = {node: float("inf") for node in self.books}
        previous: Dict[str, Optional[str]] = {node: None for node in self.books}
        distances[source_id] = 0.0

        min_heap: List[Tuple[float, str]] = [(0.0, source_id)]
        visited: Set[str] = set()

        while min_heap:
            current_dist, current_id = heapq.heappop(min_heap)
            if current_id in visited:
                continue
            visited.add(current_id)

            if current_id == target_id:
                break

            for edge in self.adjacency[current_id]:
                if edge.neighbor in visited:
                    continue
                new_dist = current_dist + edge.weight
                if new_dist < distances[edge.neighbor]:
                    distances[edge.neighbor] = new_dist
                    previous[edge.neighbor] = current_id
                    heapq.heappush(min_heap, (new_dist, edge.neighbor))

        # Reconstruct path
        path: List[str] = []
        node: Optional[str] = target_id
        if distances[target_id] == float("inf"):
            return float("inf"), []

        while node is not None:
            path.append(node)
            node = previous[node]
        path.reverse()
        return distances[target_id], path

    # ---------------- Kruskal's Minimum Spanning Tree ----------------

    def minimum_spanning_tree(self) -> List[Tuple[str, str, float]]:
        """
        Kruskal's MST using Union-Find, identifying the minimal set of
        similarity links needed to connect the entire book catalogue
        (useful for building an efficient recommendation backbone).
        """
        parent: Dict[str, str] = {node: node for node in self.books}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str, y: str) -> bool:
            root_x, root_y = find(x), find(y)
            if root_x == root_y:
                return False
            parent[root_x] = root_y
            return True

        all_edges: List[Tuple[float, str, str]] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        for node, edges in self.adjacency.items():
            for edge in edges:
                pair = tuple(sorted((node, edge.neighbor)))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    all_edges.append((edge.weight, node, edge.neighbor))

        all_edges.sort(key=lambda e: e[0])

        mst: List[Tuple[str, str, float]] = []
        for weight, u, v in all_edges:
            if union(u, v):
                mst.append((u, v, weight))
        return mst

    # ---------------- Recommendation Helper ----------------

    def recommend(self, book_id: str, top_n: int = 3) -> List[Tuple[str, float]]:
        """Return the top-N most similar (lowest weight) neighboring books."""
        edges = sorted(self.adjacency.get(book_id, []), key=lambda e: e.weight)
        return [(e.neighbor, e.weight) for e in edges[:top_n]]

    # ---------------- CSV Persistence ----------------

    def save_books_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["book_id", "title", "author", "genre", "rating"])
            writer.writeheader()
            for book in self.books.values():
                writer.writerow(book.to_csv_row())

    def save_edges_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["book_id_1", "book_id_2", "weight"])
            seen_pairs: Set[Tuple[str, str]] = set()
            for node, edges in self.adjacency.items():
                for edge in edges:
                    pair = tuple(sorted((node, edge.neighbor)))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        writer.writerow([pair[0], pair[1], edge.weight])

    def load_books_csv(self, path: str) -> None:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.add_book(Book(
                    book_id=row["book_id"],
                    title=row["title"],
                    author=row["author"],
                    genre=row["genre"],
                    rating=float(row["rating"]),
                ))

    def load_edges_csv(self, path: str) -> None:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.add_similarity(row["book_id_1"], row["book_id_2"], float(row["weight"]))


# --------------------------------------------------------------------------
# Demo / CLI
# --------------------------------------------------------------------------

def build_sample_graph() -> BookGraph:
    graph = BookGraph()
    sample_books = [
        Book("B1", "Dune", "Frank Herbert", "Sci-Fi", 4.8),
        Book("B2", "Foundation", "Isaac Asimov", "Sci-Fi", 4.7),
        Book("B3", "Neuromancer", "William Gibson", "Sci-Fi", 4.5),
        Book("B4", "The Hobbit", "J.R.R. Tolkien", "Fantasy", 4.7),
        Book("B5", "Mistborn", "Brandon Sanderson", "Fantasy", 4.6),
        Book("B6", "1984", "George Orwell", "Dystopian", 4.9),
    ]
    for b in sample_books:
        graph.add_book(b)

    graph.add_similarity("B1", "B2", 1.0)
    graph.add_similarity("B2", "B3", 1.5)
    graph.add_similarity("B1", "B3", 2.0)
    graph.add_similarity("B4", "B5", 1.0)
    graph.add_similarity("B3", "B6", 2.5)
    graph.add_similarity("B1", "B4", 3.0)
    return graph


def main() -> None:
    graph = build_sample_graph()

    print("BFS from B1:", graph.bfs("B1"))
    print("DFS from B1:", graph.dfs("B1"))

    distance, path = graph.shortest_path("B1", "B6")
    print(f"Shortest similarity-path B1 -> B6: distance={distance}, path={path}")

    mst = graph.minimum_spanning_tree()
    print("Minimum Spanning Tree (recommendation backbone):")
    for u, v, w in mst:
        print(f"  {u} -- {v} (weight={w})")

    print("Top recommendations for B1:", graph.recommend("B1", top_n=2))

    graph.save_books_csv("books.csv")
    graph.save_edges_csv("book_similarities.csv")
    print("Saved books.csv and book_similarities.csv")


if __name__ == "__main__":
    main()
