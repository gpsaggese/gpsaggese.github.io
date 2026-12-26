from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from research_journey import evidence, matched_stages, encoder_table, backbone_table, movement_table, v10_table
from v64_report import load_archive

def test_research_evidence():
    e=evidence(ROOT)
    assert len(matched_stages(e))==13
    assert "iTransformer" in backbone_table(e).index
    assert "clip_crudebert" in encoder_table(e).index
    assert np.isfinite(matched_stages(e).model_rmse).all()

def test_large_move_groups_and_v10():
    f,*_=load_archive(ROOT)
    m=movement_table(f)
    assert len(m)==36
    assert list(m.query("asset=='WTI' and h==1").n)==[72,416]
    assert m.query("asset=='WTI' and h==126 and scope=='large'").n.iloc[0]==0
    assert len(v10_table(ROOT))==18
