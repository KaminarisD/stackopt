import pytest

from stackopt.warehouse import Warehouse


@pytest.fixture
def warehouse():
    return Warehouse(
        stacks=[
            [8, 3, 5],
            [6, 2, 9],
            [1, 7, 4],
            [10]
        ],
        max_height=4
    )


def test_initial_state(warehouse):
    assert warehouse.n_boxes == 10
    assert warehouse.capacity == 16
    assert warehouse.target == 1
    assert warehouse.occupancy == pytest.approx(0.625)


def test_valid_relocations(warehouse):
    assert warehouse.valid_relocations() == [
        (2, 0),
        (2, 1),
        (2, 3)
    ]


def test_relocation(warehouse):
    box = warehouse.relocate(2, 3)

    assert box == 4
    assert warehouse.stacks[2] == [1, 7]
    assert warehouse.stacks[3] == [10, 4]
    assert warehouse.relocations == 1
    assert warehouse.n_boxes == 10


def test_invalid_relocation(warehouse):
    with pytest.raises(ValueError):
        warehouse.relocate(0, 1)


def test_blocked_retrieval(warehouse):
    with pytest.raises(ValueError):
        warehouse.retrieve()


def test_retrieval(warehouse):
    warehouse.relocate(2, 3)
    warehouse.relocate(2, 0)

    assert warehouse.can_retrieve()

    box = warehouse.retrieve()

    assert box == 1
    assert warehouse.target == 2
    assert warehouse.n_boxes == 9
    assert warehouse.relocations == 2


def test_copy(warehouse):
    copied = warehouse.copy()

    copied.relocate(2, 3)

    assert warehouse.relocations == 0
    assert copied.relocations == 1


def test_full_stack():
    warehouse = Warehouse(
        stacks=[[1, 2], [3, 4], []],
        max_height=2
    )

    assert warehouse.valid_relocations() == [(0, 2)]


def test_finished():
    warehouse = Warehouse(
        stacks=[[1], []],
        max_height=2
    )

    warehouse.retrieve()

    assert warehouse.is_finished
    assert warehouse.target is None
    assert warehouse.valid_relocations() == []
