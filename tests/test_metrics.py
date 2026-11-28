import copy

import numpy as np

from hieplace.metrics import measure
from hieplace.model import human_poses, make_synthetic, is_legal
from hieplace.placement import random_legal


def test_occupied_area_is_invariant_not_a_claimed_improvement():
    board = make_synthetic()
    before = measure(board, human_poses(board))
    after = measure(board, random_legal(board, seed=17))
    assert before['occupied_area_ratio'] == after['occupied_area_ratio']
    assert after['legal'] and after['fixed_max_displacement'] == 0


def test_small_clearance_violation_is_rejected_by_independent_oracle():
    board = make_synthetic()
    board['components'] = copy.deepcopy(board['components'][:2])
    for c in board['components']:
        c.update(width=1., height=1., fixed=False)
    board['obstacles'] = []
    board['nets'] = []
    assert not is_legal(board, np.array([[2., 5., 0.], [3.2 - 5e-8, 5., 0.]]), .2)
