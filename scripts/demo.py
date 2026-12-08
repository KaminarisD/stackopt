from stackopt.warehouse import Warehouse


warehouse = Warehouse(
    stacks=[
        [8, 3, 5],
        [6, 2, 9],
        [1, 7, 4],
        [10]
    ],
    max_height=4
)

print("Initial configuration:")
warehouse.display()

print("\nValid relocations:")
print(warehouse.valid_relocations())

warehouse.relocate(2, 3)

print("\nAfter relocating box 4:")
warehouse.display()

warehouse.relocate(2, 0)

print("\nAfter relocating box 7:")
warehouse.display()

warehouse.retrieve()

print("\nAfter retrieving box 1:")
warehouse.display()
