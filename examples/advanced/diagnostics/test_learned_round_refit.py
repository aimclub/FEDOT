import json
import os
from pathlib import Path
import shutil
import pytest
from learned_round_refit import compress_rounds,worker,audit_output


def test_integer_mean_uses_retained_rounds_not_tree_count():
    assert compress_rounds([12,18,24],3,100)==([4,6,8],6)


@pytest.mark.parametrize('counts',[[3,6],[3,6,0],[3,7,9],[3,6,303],[True,6,9]])
def test_partial_or_incompatible_counts_rejected(counts):
    with pytest.raises(ValueError):compress_rounds(counts,3,100)


@pytest.mark.skipif(not os.environ.get('FEDOT_H35_STAGE'),reason='isolated model host')
def test_actual_refit_serialization_and_corruption(tmp_path):
    out=tmp_path/'original';out.mkdir();worker(Path(os.environ['FEDOT_H35_STAGE']),out,smoke=True)
    assert audit_output(out,smoke=True)['rows']==30
    bad=tmp_path/'damaged';shutil.copytree(out,bad);path=bad/'result.json';r=json.loads(path.read_text());r['policy']['refit_rounds']+=1;path.write_text(json.dumps(r))
    with pytest.raises(AssertionError):audit_output(bad,smoke=True)
