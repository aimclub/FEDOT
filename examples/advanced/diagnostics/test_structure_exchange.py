import sys
import pytest
from structure_exchange import decisions, exchanges, graph_id, matchings, proxy, rebuild, runtime, tree


def test_matchings():
    pairs = list(matchings())
    assert len(set(pairs)) == 15 and pairs[0] == ('01', '23')
    assert all(len(set(''.join(p))) == 4 for p in pairs)


def test_primary_and_malformed():
    t = tree('(/n_scaling;;/n_normalization;)/n_logit')
    assert len(t[1]) == 2 and proxy(t, t) == (0, 0)
    with pytest.raises(ValueError):
        tree('(/n_scaling;)/n_logit-extra')


def test_matching_targets_nonleafs():
    a = tree('((/n_pca;)/n_scaling;)/n_dt')
    b = tree('((/n_scaling;)/n_pca;)/n_logit')
    c = tree('(/n_scaling;)/n_knn')
    assert decisions([a, c, b, c, c])['compatible'][0] == '02'


@pytest.mark.skipif(sys.platform == 'win32', reason='requires frozen GOLEM')
def test_real_cuts():
    gp = runtime()
    texts = ['((/n_normalization;)/n_scaling;)/n_rf_{\'n_jobs\': 1}',
             '((/n_scaling;)/n_normalization;)/n_dt']
    graphs = [rebuild(tree(s)) for s in texts]
    assert [graph_id(gp, g) for g in graphs] == texts
    cuts = exchanges(gp, *graphs)
    assert any(set(pair)-set(texts) for pair in cuts)
    assert [graph_id(gp, g) for g in graphs] == texts
