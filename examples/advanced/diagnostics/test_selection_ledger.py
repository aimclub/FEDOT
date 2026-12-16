import pytest
from selection_ledger import analyse


def individual(uid, score, names):
    nodes = [dict(uid=str(i), content=dict(name=name, params={}),
                  _nodes_from=[str(i+1)] if i+1 < len(names) else [])
             for i, name in enumerate(names)]
    return dict(uid=uid, fitness={'_values': [score, len(nodes)/10]},
                graph={'operator': {'_nodes': nodes[::-1]}})


def example():
    return dict(_objective=dict(is_multi_objective=False, metric_names=['neg_log_loss', 'node_number']),
                individuals_pool=[individual('x', None, ['rf']), individual('a', .5, ['logit', 'scaling']),
                                  individual('b', .4, ['rf', 'logit', 'scaling'])],
                _generations=[dict(label=k, data=v) for k, v in [
                    ('initial_assumptions', ['x']), ('extended_initial_assumptions', ['a']),
                    ('', ['a', 'b']), ('final_choices', ['b']), ('tuning_iteration_1', ['unknown'])]],
                archive_history=[['x'], ['a'], ['b'], ['b']])


def test_displaced():
    r = analyse(example())
    assert r['valid'] == 2 and r['unscored'] == r['generations'] == 1
    assert r['linear_led'] and not r['linear_won'] and r['exact_min']
    assert r['shared_params'] and r['default_linear'] == [.5]


def test_complexity_tie_and_archive_guard():
    x = example()
    x['individuals_pool'][2]['fitness']['_values'][0] = .5
    assert analyse(x)['linear_better']
    x['archive_history'][-1] = ['a']
    with pytest.raises(ValueError):
        analyse(x)


def test_zero_steps():
    x = example()
    x['_generations'].pop(2)
    x['_generations'][2]['data'] = ['a']
    x['archive_history'][2] = ['a']
    r = analyse(x)
    assert r['generations'] == 0 and r['linear_won'] and not r['shared_params']
