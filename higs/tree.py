class Hierarchy:
    def __init__(self, children: list[list[int]]) -> None:
        self.children = children
        self.node_count = len(children)
        self.reachable = [set() for _ in range(self.node_count)]
        self._populate_reachable(0)

    def _populate_reachable(self, node: int) -> None:
        self.reachable[node].add(node)
        for child in self.children[node]:
            self._populate_reachable(child)
            self.reachable[node].update(self.reachable[child])

    def subtree_weights(self, probabilities: list[float]) -> list[float]:
        weights = [0.0 for _ in range(self.node_count)]

        def visit(node: int) -> float:
            weights[node] = probabilities[node]
            for child in self.children[node]:
                weights[node] += visit(child)
            return weights[node]

        visit(0)
        return weights

    def build_separator_anchors(self, count: int) -> list[int]:
        if count <= 0 or self.node_count <= 0:
            return []
        count = min(count, self.node_count)
        adjacency = [set(children) for children in self.children]
        for parent, children in enumerate(self.children):
            for child in children:
                adjacency[child].add(parent)
        depth = [-1] * self.node_count
        depth[0] = 0
        order = [0]
        position = 0
        while position < len(order):
            node = order[position]
            position += 1
            for child in self.children[node]:
                depth[child] = depth[node] + 1
                order.append(child)
        for node in range(self.node_count):
            if depth[node] == -1:
                depth[node] = self.node_count + node

        def component_root(component: set[int]) -> int:
            return min(component, key=lambda node: (depth[node], node))

        def split_component(
            component: set[int],
            part_count: int,
        ) -> tuple[tuple[set[int], int], tuple[set[int], int]] | None:
            size = len(component)
            part_count = min(part_count, size)
            if part_count <= 1 or size <= 1:
                return None
            root = component_root(component)
            parent = {root: -1}
            children = {node: [] for node in component}
            traversal = [root]
            position = 0
            while position < len(traversal):
                node = traversal[position]
                position += 1
                for neighbor in adjacency[node]:
                    if neighbor in component and neighbor not in parent:
                        parent[neighbor] = node
                        children[node].append(neighbor)
                        traversal.append(neighbor)
            subtree_size = {node: 1 for node in component}
            for node in reversed(traversal):
                for child in children[node]:
                    subtree_size[node] += subtree_size[child]
            best = None
            for node in traversal:
                if parent[node] == -1:
                    continue
                first_size = subtree_size[node]
                second_size = size - first_size
                lower = max(1, part_count - second_size)
                upper = min(first_size, part_count - 1)
                if lower > upper:
                    continue
                ideal = part_count * first_size / size
                if ideal < lower:
                    first_parts = lower
                elif ideal > upper:
                    first_parts = upper
                else:
                    first_parts = int(ideal + 0.5)
                first_parts = max(lower, min(upper, first_parts))
                second_parts = part_count - first_parts
                score = (
                    max(first_size / first_parts, second_size / second_parts),
                    abs(first_size / first_parts - second_size / second_parts),
                    max(first_size, second_size),
                    min(node, parent[node]),
                )
                if best is None or score < best[0]:
                    best = (score, node, first_parts)
            if best is None:
                return None
            _, cut_node, first_parts = best
            first_component = set()
            stack = [cut_node]
            while stack:
                node = stack.pop()
                first_component.add(node)
                stack.extend(children[node])
            second_component = component - first_component
            return (
                (first_component, first_parts),
                (second_component, part_count - first_parts),
            )

        pending = [(set(range(self.node_count)), count)]
        roots = []
        while pending:
            component, part_count = pending.pop()
            part_count = min(part_count, len(component))
            if part_count <= 1 or len(component) <= 1:
                roots.append(component_root(component))
                continue
            split = split_component(component, part_count)
            if split is None:
                roots.append(component_root(component))
                continue
            first, second = split
            pending.append(second)
            pending.append(first)
        roots.sort(key=lambda node: (depth[node], node))
        return roots
