from copy import deepcopy


class Warehouse:
    def __init__(self, stacks, max_height):
        self.stacks = [list(stack) for stack in stacks]
        self.max_height = max_height
        self.n_stacks = len(self.stacks)

        self.relocations = 0
        self.retrieved = []

        self._validate_configuration()

    def _validate_configuration(self):
        if type(self.max_height) is not int or self.max_height <= 0:
            raise ValueError("Maximum height must be a positive integer.")

        if self.n_stacks < 2:
            raise ValueError("At least two stacks are required.")

        if any(len(stack) > self.max_height
               for stack in self.stacks):
            raise ValueError("Stack exceeds maximum height.")

        boxes = [
            box
            for stack in self.stacks
            for box in stack
        ]

        if any(type(box) is not int for box in boxes):
            raise ValueError("Box priorities must be integers.")

        if len(boxes) != len(set(boxes)):
            raise ValueError("Box priorities must be unique.")

    @property
    def n_boxes(self):
        return sum(len(stack) for stack in self.stacks)

    @property
    def capacity(self):
        return self.n_stacks * self.max_height

    @property
    def occupancy(self):
        return self.n_boxes / self.capacity

    @property
    def target(self):
        boxes = [
            box
            for stack in self.stacks
            for box in stack
        ]

        return min(boxes) if boxes else None

    @property
    def is_finished(self):
        return self.n_boxes == 0

    def find_target_stack(self):
        target = self.target
        for i, stack in enumerate(self.stacks):
            if target in stack:
                return i

        return None

    def can_retrieve(self):
        if self.is_finished:
            return False

        source = self.find_target_stack()

        return self.stacks[source][-1] == self.target

    def valid_relocations(self):
        if self.is_finished or self.can_retrieve():
            return []

        source = self.find_target_stack()

        return [
            (source, destination)
            for destination in range(self.n_stacks)
            if destination != source
            and len(self.stacks[destination]) < self.max_height
        ]

    def relocate(self, source, destination):
        if (source, destination) not in self.valid_relocations():
            raise ValueError("Invalid relocation.")

        box = self.stacks[source].pop()

        self.stacks[destination].append(box)

        self.relocations += 1

        return box

    def retrieve(self):
        if not self.can_retrieve():
            raise ValueError("Target box cannot be retrieved.")

        source = self.find_target_stack()

        box = self.stacks[source].pop()

        self.retrieved.append(box)

        return box

    def get_state(self):
        return tuple(
            tuple(stack)
            for stack in self.stacks
        )

    def copy(self):
        return deepcopy(self)

    def display(self):
        for level in reversed(range(self.max_height)):

            row = []

            for stack in self.stacks:

                if len(stack) > level:
                    row.append(f"[{stack[level]:3d}]")
                else:
                    row.append("     ")

            print(" ".join(row))

        print("-" * (6 * self.n_stacks - 1))

        print(" ".join(
            f"  {i:2d} "
            for i in range(self.n_stacks)
        ))

        print(f"\nNext target: {self.target}")
        print(f"Relocations: {self.relocations}")
        print(f"Occupancy: {self.occupancy:.1%}")
