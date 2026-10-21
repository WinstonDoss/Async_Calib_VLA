import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('screen', Path(__file__).parents[1]/'scripts/screen_metaworld_tasks.py')
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def evidence():
    call = dict(contract_valid=True, visual_inputs=dict(real=1, masked_placeholders=0,total=1),
                image_shapes=[[1,3,512,512]], image_mask_values=[[True]],
                raw_state_shape=[1,4], prepared_state_shape=[1,32],
                model_batch=dict(task_id_input_present=False, image_keys=['observation.images.camera1'],
                                 language_token_keys=['observation.language.tokens','observation.language.attention_mask']),
                devices=dict(policy_parameter_devices=['cuda:0'],model_inputs={'observation.state':'cuda:0'}))
    audit=dict(task='reach-v3', seed=1000, condition='no_padding', errors=[], audit_errors=[],
               runtime={'cuda_available':True}, reset_events=[{'seed':1000}], model_calls=[call])
    trace=[dict(step=1,reward=2.,info={'is_success':True})]
    result=dict(overall={'n_episodes':1},per_task=[dict(task_group='metaworld-reach-v3',
                metrics={'successes':[True],'sum_rewards':[2.]})])
    return audit, trace, result


def test_screening_validates_lengths_and_raw_success():
    record=screen.validate_episode('reach-v3',1000,*evidence())
    assert record['episode_length'] == 1
    assert record['success'] is True
    assert record['return'] == 2.


@pytest.mark.parametrize('fault', ['camera','device','task','return','success','length'])
def test_screening_rejects_broken_evidence(fault):
    audit, trace, result = evidence()
    if fault == 'camera': audit['model_calls'][0]['visual_inputs']['total']=3
    if fault == 'device': audit['model_calls'][0]['devices']['policy_parameter_devices']=['cpu']
    if fault == 'task': result['per_task'][0]['task_group']='metaworld-push-v3'
    if fault == 'return': trace[0]['reward']=3.
    if fault == 'success': trace[0]['info']['is_success']=False
    if fault == 'length': trace[0]['step']=2
    with pytest.raises(AssertionError):
        screen.validate_episode('reach-v3',1000,audit,trace,result)
