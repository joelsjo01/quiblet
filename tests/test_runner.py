"""Bounded discovery observations for the larger real case populations."""

import json

import pytest
import torch

from quiblet import runner
from quiblet.sandbox import MAX_MESSAGE


@pytest.mark.parametrize('count,classes,page', [(1990,2,128),(5000,100,16)])
def test_large_evaluations_keep_summaries_and_page_raw_observations(monkeypatch,tmp_path,count,classes,page):
    class Pair:
        config={'case_id':'fixture','case_group':'fixture','strategies':['unchanged']}
        manifest={}
        execution={'seconds_per_strategy':10,'max_calls':1024,'max_target_examples':100000}
        blocks=['layer.0']
        label_names=list(range(classes))
        observation_page_size=page
        tokenization={}
        healthy=False
        forward_examples=0
        def inputs(self,rows): return list(range(len(rows)))
        def verify_reset(self,inputs): return {}
        def predict(self,candidate,inputs,**kwargs):
            return torch.nn.functional.one_hot(torch.zeros(len(inputs),dtype=torch.long),classes).float()
        def costs(self):
            return dict(forward_seconds=0,intervention_seconds=0,forward_examples=0,padded_tokens=0)

    rows=[dict(id=str(i),group=str(i),label=0,round='fixture',index=i+20000) for i in range(count)]
    monkeypatch.setattr(runner,'open_target',lambda *a,**k:Pair())
    monkeypatch.setattr(runner,'load_partition',lambda *a:rows)
    monkeypatch.setattr(runner,'write_json',lambda *a:None)
    def execute(source,handler,**kwargs):
        assert len(handler('describe',{})['label_names'])==classes
        example=handler('examples',{'indices':[3]})['examples'][0]
        assert example['index']==3 and example['source_index']==20003
        candidate={'kind':'weights','alpha':1}
        full=handler('evaluate',{'candidate':candidate})
        assert len(full['predictions'])==count and 'probabilities' not in full
        observations=[full]
        for indices in (list(range(page)),list(range(page+1))):
            result=handler('evaluate',{'candidate':candidate,'indices':indices})
            assert ('probabilities' in result)==(len(indices)<=page)
            if len(indices)<=page:
                assert len(result['probabilities'][0])==classes
                assert result['labels']==[0]*page
            observations.append(result)
        for result in observations:
            assert len(json.dumps({'id':1,'result':result}).encode())<=MAX_MESSAGE
        return {'status':'ok','candidate':candidate,'calls':[]}
    monkeypatch.setattr(runner,'run_strategy',execute)
    result=runner.compare(tmp_path,tmp_path/'output.json')
    assert result['strategies']['unchanged']['execution']['status']=='ok'
