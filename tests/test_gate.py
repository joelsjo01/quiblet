from pathlib import Path
import random

import pytest
import torch

from quiblet.targets import TargetPair, validate_candidate
from quiblet.checking import score_case


def run(api):
    namespace = {}
    exec(Path('strategies/gate.py').read_text(), namespace)
    return namespace['investigate'](api)


class EndpointAPI:
    def __init__(self, old, new, labels, groups=None):
        self.old, self.new = torch.tensor(old), torch.tensor(new)
        self.labels = labels
        self.groups = groups or [f'component-{i}' for i in range(len(labels))]
        self.calls = []

    def describe(self):
        return {'n_examples': len(self.labels), 'observation_page_size': 3,
                'label_names': list(range(self.new.shape[1])),
                'updated': {'no_observed_regressions': not any(
                    a == y and b != y for a,b,y in zip(self.old.argmax(-1), self.new.argmax(-1),self.labels))}}

    def evaluate(self, candidate, indices):
        self.calls.extend(indices)
        return {'reference_confidence': self.old[indices].max(-1).values.tolist(),
                'updated_confidence': self.new[indices].max(-1).values.tolist(),
                'reference_predictions': self.old[indices].argmax(-1).tolist(),
                'updated_predictions': self.new[indices].argmax(-1).tolist(),
                'labels': [self.labels[i] for i in indices], 'groups': [self.groups[i] for i in indices]}


def test_gate_recovers_regressions_while_retaining_gains_and_stable_behavior():
    api = EndpointAPI([[.9,.1],[.6,.4],[.05,.95]]*10,
                      [[.4,.6],[.1,.9],[.2,.8]]*10,[0,1,1]*10)
    candidate = run(api)
    pair = TargetPair.__new__(TargetPair)
    pair.blocks, pair.label_names = [], ['negative','positive']
    result = pair.predict(candidate, list(range(30)), endpoints=(api.old,api.new))
    score = score_case(api.labels, api.old.argmax(-1).tolist(), api.new.argmax(-1).tolist(), result.argmax(-1).tolist())
    assert score['observed_pareto_improvement']
    assert score['cohorts']['regression']['candidate_correct'] == 10
    assert sorted(api.calls) == list(range(30))


def test_gate_cannot_distinguish_identical_evidence_with_conflicting_labels():
    api = EndpointAPI([[.9,.1]]*20, [[.4,.6]]*20, [0,1]*10)
    assert run(api)['kind'] == 'weights'


def test_conditional_gate_executes_reference_only_where_needed_and_retains_probabilities():
    class Pair(TargetPair):
        def __init__(self):
            self.blocks=[]; self.label_names=['a','b']; self.calls=[]
        def predict(self, candidate, inputs, **kwargs):
            if candidate['kind']=='weights':
                self.calls.append((candidate['alpha'],list(inputs)))
                return torch.tensor([[.9,.1] if candidate['alpha']==0 else
                                     ([.4,.6] if i==0 else [.1,.9]) for i in inputs])
            return super().predict(candidate,inputs,**kwargs)
    pair=Pair()
    c={'kind':'gate','min_reference_confidence':.8,'max_updated_confidence':.7,'reference_label':0}
    result=pair.predict(c,[0,1])
    assert pair.calls==[(1,[0,1]),(0,[0])]
    torch.testing.assert_close(result,torch.tensor([[.9,.1],[.1,.9]]))


@pytest.mark.parametrize('change',[
 {'min_reference_confidence':float('nan')}, {'max_updated_confidence':1.1},
 {'reference_label':True}, {'reference_label':2}, {'unknown':0},
])
def test_invalid_gates_rejected(change):
    c={'kind':'gate','min_reference_confidence':.8,'max_updated_confidence':.7,'reference_label':None,**change}
    with pytest.raises(ValueError): validate_candidate(c,[],2)


def test_binary_threshold_rejected_for_multiclass_target():
    with pytest.raises(ValueError): validate_candidate({'kind':'threshold','threshold':.5},[],100)


def endpoint_rows(api):
    return list(zip(api.old.max(-1).values.tolist(), api.new.max(-1).values.tolist(),
                    api.old.argmax(-1).tolist(), api.new.argmax(-1).tolist(), api.labels))


def gate_rank(candidate, rows):
    if candidate['kind'] == 'weights':
        return (0, 0)
    recovered = routed = 0
    for old_conf, new_conf, old, new, label in rows:
        use_old = (old != new and old_conf >= candidate['min_reference_confidence']
                   and new_conf <= candidate['max_updated_confidence']
                   and (candidate['reference_label'] is None or old == candidate['reference_label']))
        if use_old:
            if new == label:
                return None
            recovered += old == label
            routed += 1
    return (recovered, -routed)


def exhaustive_gate_rank(rows, classes):
    best = (0, 0)
    for label in [None, *range(classes)]:
        for minimum in {0.0, 1.0, *(r[0] for r in rows)}:
            for maximum in {0.0, 1.0, *(r[1] for r in rows)}:
                rank = gate_rank({'kind': 'gate', 'min_reference_confidence': minimum,
                                  'max_updated_confidence': maximum, 'reference_label': label}, rows)
                if rank is not None:
                    best = max(best, rank)
    return best


def test_multiclass_gate_searches_label_specific_rectangles():
    api = EndpointAPI([[.05, .15, .8], [.8, .15, .05], [.7, .2, .1]],
                      [[.6, .25, .15], [.25, .6, .15], [.7, .2, .1]], [2, 1, 0])
    candidate = run(api)
    assert candidate['kind'] == 'gate'
    assert candidate['reference_label'] == 2
    assert gate_rank(candidate, endpoint_rows(api)) == (1, -1)
    pair = TargetPair.__new__(TargetPair)
    pair.blocks, pair.label_names = [], ['a', 'b', 'c']
    result = pair.predict(candidate, list(range(3)), endpoints=(api.old, api.new))
    assert result.argmax(-1).tolist() == [2, 1, 0]


@pytest.mark.parametrize('classes', [2, 3, 5])
@pytest.mark.parametrize('seed', range(6))
def test_exact_gate_matches_full_rectangular_grid_and_runtime(classes, seed):
    rng = random.Random(seed * 100 + classes)
    def probabilities():
        weights = [rng.randrange(1, 5) for _ in range(classes)]
        return [weight / sum(weights) for weight in weights]
    api = EndpointAPI([probabilities() for _ in range(21)],
                      [probabilities() for _ in range(21)],
                      [rng.randrange(classes) for _ in range(21)])
    candidate = run(api)
    rows = endpoint_rows(api)
    assert gate_rank(candidate, rows) == exhaustive_gate_rank(rows, classes)
    if candidate['kind'] == 'gate':
        pair = TargetPair.__new__(TargetPair)
        pair.blocks, pair.label_names = [], list(range(classes))
        actual = pair.predict(candidate, list(range(21)), endpoints=(api.old, api.new))
        expected = api.new.clone()
        for index, (old_conf, new_conf, old, new, _) in enumerate(rows):
            if (old != new and old_conf >= candidate['min_reference_confidence']
                    and new_conf <= candidate['max_updated_confidence']
                    and (candidate['reference_label'] is None or old == candidate['reference_label'])):
                expected[index] = api.old[index]
        assert torch.equal(actual, expected)
    if api.calls:
        assert sorted(api.calls) == list(range(21))
    order = list(range(21))
    rng.shuffle(order)
    reordered = EndpointAPI(api.old[order].tolist(), api.new[order].tolist(),
                           [api.labels[index] for index in order])
    assert run(reordered) == candidate
