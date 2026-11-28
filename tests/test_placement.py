"""Behavioral contracts specified before placement implementation."""

import copy
import itertools

import numpy as np
import pytest

from hieplace.placement import (
    align_components,
    knapsack_select,
    optimize,
    random_legal,
    reorder_priority,
    relaxed_module_centers,
    solve_hpwl,
)
from hieplace.model import human_poses, is_legal, make_synthetic


def test_designed_reference_is_itself_a_legal_baseline():
    board = make_synthetic()
    assert is_legal(board, human_poses(board), 0.1)


def test_priority_reordering_removes_a_real_crossing_without_moving_core():
    board = dict(schema_version=1, name='crossing', width=15., height=10., obstacles=[],
                 components=[dict(ref='U1', x=5., y=5., width=4., height=4., rotation=0,
                                  fixed=True, side='front', kind='core'),
                             dict(ref='R1', x=10., y=4., width=1., height=1., rotation=0,
                                  fixed=False, side='front', kind='passive'),
                             dict(ref='R2', x=10., y=6., width=1., height=1., rotation=0,
                                  fixed=False, side='front', kind='passive')],
                 nets=[dict(name='A', pins=[[0,2.,1.],[1,0.,0.]], weight=3., priority=True),
                       dict(name='B', pins=[[0,2.,-1.],[2,0.,0.]], weight=3., priority=True)])
    result, info = reorder_priority(board, human_poses(board), [1,2], clearance=.1)
    assert info['crossings_before'] == 1
    assert info['crossings_after'] == 0
    assert is_legal(board, result, .1)
    assert np.array_equal(result[0], human_poses(board)[0])


def test_knapsack_matches_exhaustive_oracle():
    sizes = [3, 4, 5, 2]
    values = [5.0, 6.0, 9.0, 3.0]
    chosen = knapsack_select(sizes, values, 9)
    oracle = max(sum(v for v, b in zip(values, bits) if b)
                 for bits in itertools.product([False, True], repeat=4)
                 if sum(w for w, b in zip(sizes, bits) if b) <= 9)
    assert sum(sizes[i] for i in chosen) <= 9
    assert sum(values[i] for i in chosen) == oracle
    assert len(chosen) == len(set(chosen))


def test_random_is_seeded_legal_and_preserves_fixed():
    board = make_synthetic()
    one = random_legal(board, seed=19, clearance=0.1)
    assert np.array_equal(one, random_legal(board, seed=19, clearance=0.1))
    assert is_legal(board, one, 0.1)
    baseline = human_poses(board)
    fixed = [i for i, c in enumerate(board['components']) if c['fixed']]
    assert np.array_equal(one[fixed], baseline[fixed])
    assert not np.array_equal(one, baseline)


def test_direct_mp_solves_two_component_known_optimum():
    board = {'schema_version': 1, 'name': 'oracle', 'width': 10., 'height': 10.,
             'components': [
                 {'ref': 'A', 'x': 2., 'y': 5., 'width': 1., 'height': 1.,
                  'rotation': 0, 'side': 'front', 'fixed': True, 'kind': 'core'},
                 {'ref': 'B', 'x': 8., 'y': 5., 'width': 1., 'height': 1.,
                  'rotation': 0, 'side': 'front', 'fixed': False, 'kind': 'passive'}],
             'nets': [{'name': 'N', 'weight': 1., 'priority': False,
                       'pins': [[0, 0., 0.], [1, 0., 0.]]}], 'obstacles': []}
    answer = solve_hpwl(board, human_poses(board), clearance=0.2,
                        time_limit=5., reduced=False)
    assert answer['success'], answer
    assert answer['objective'] == pytest.approx(1.2, abs=1e-5)
    assert is_legal(board, answer['poses'], 0.2)


def test_relaxation_handles_coincident_modules_without_nan():
    centers, info = relaxed_module_centers(
        np.array([[5., 5.], [5., 5.]]), np.array([1., 1.]),
        np.array([[0., 1.], [1., 0.]]), 10., 10., seed=3)
    assert np.isfinite(centers).all()
    assert ((centers >= 1.) & (centers <= 9.)).all()
    assert np.linalg.norm(centers[0] - centers[1]) > 1e-3
    assert 'success' in info


def test_optimizer_preserves_input_and_returns_legal_improvement():
    board = make_synthetic()
    original = copy.deepcopy(board)
    initial = random_legal(board, seed=3, clearance=0.1)
    answer = optimize(board, initial, seed=3, clearance=0.1,
                      time_limit=3., iterations=1500)
    assert board == original
    assert is_legal(board, answer['poses'], 0.1)
    assert answer['cost_after'] <= answer['cost_before'] + 1e-6
    fixed = [i for i, c in enumerate(board['components']) if c['fixed']]
    assert np.array_equal(answer['poses'][fixed], initial[fixed])
    assert {'grouping', 'priority_dp', 'relaxation', 'mp', 'alignment'} <= set(answer['stages'])


def test_impossible_fixed_placement_reports_failure():
    board = make_synthetic()
    board['components'][0]['x'] = -3.
    with pytest.raises(ValueError, match='fixed|固定'):
        random_legal(board, seed=1, clearance=0.1)


def test_alignment_does_not_improve_by_leaving_the_cell():
    board = make_synthetic()
    board["components"] = [
        {**board["components"][3], "ref": f"R{i}", "x": x, "y": y,
         "width": .5, "height": .5, "fixed": i != 0}
        for i, (x, y) in enumerate(((7.8, 3.), (8.2, 2.), (6., 5.)))
    ]
    board["nets"] = []
    board["obstacles"] = []
    aligned, stage = align_components(board, human_poses(board), clearance=0.)
    assert stage["before"] == 1 and stage["after"] == 0
    assert aligned[0].tolist() == [6., 3., 0.]
