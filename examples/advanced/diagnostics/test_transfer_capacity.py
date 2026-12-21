from transfer_capacity import ARMS, BASE, project, replay, shortlist


def test_exclusion_and_ties():
    tasks = {n: ('1-auc', dict.fromkeys(ARMS, .4)) for n in 'abcd'}
    tasks['other'] = ('logloss', dict.fromkeys(ARMS, .7))
    tasks['other'][1]['xgboost_l2'] = .01
    tasks['a'][1]['xgboost_l2'] = .02
    assert shortlist(tasks, 'a') == BASE
    tasks['a'][1]['lgbm_l2'] = .01
    assert shortlist(tasks, 'a') == BASE
    for n, arm in zip('bcd', ARMS[3:]):
        tasks[n][1][arm] = .2
    assert shortlist(tasks, 'a') == ARMS[3:]


def test_train_projection():
    row = dict(metric='logloss', choice=dict(scores=dict.fromkeys(ARMS, .3)))
    before = project(row)
    row['scores'] = dict.fromkeys(ARMS, float('nan'))
    assert project(row) == before


def test_gate():
    tasks = {n: ('logloss' if n in 'ab' else '1-auc', dict.fromkeys(ARMS, .4)) for n in 'abcd'}
    for _, scores in tasks.values():
        scores['catboost_l2'] = .2
    assert replay(tasks)['passed']
    for _, scores in tasks.values():
        scores['catboost_l2'] = .4
    assert not replay(tasks)['passed']
