#!/usr/bin/env python3
"""Build portable screening report, plots, video gallery, and evidence copies."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import statistics

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def video_frames(path):
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), path
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return count


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def publish(project, run, output):
    data = json.loads((run/'comparison.json').read_text())
    tasks = data['tasks']
    verification = json.loads((run/'verification.json').read_text())
    assert verification == {'baseline_results_unchanged': True,
                            'input_hash_check_exit': 0, 'all_episodes_valid': True}
    interpretation_path = run/'interpretation.json'
    interpretation = json.loads(interpretation_path.read_text()) if interpretation_path.exists() else {}
    if interpretation:
        assert interpretation['run_id'] == data['run_id']
    assert all(t['metrics_available'] for t in tasks), 'Do not publish numeric summaries for partial tasks'
    output.mkdir(parents=True, exist_ok=False)
    for name in ('videos','plots','contacts','evidence'):
        (output/name).mkdir()
    for name in ('protocol.json','comparison.json','verification.json','commands.jsonl',
                 'runtime-environment.json','inputs.json','pre-input-hashes.json','post-input-hashes.json'):
        shutil.copy2(run/name, output/'evidence'/name)
    shutil.copytree(run/'environment', output/'evidence/environment')
    shutil.copy2(run/'screen_metaworld_tasks.py', output/'evidence/screen_metaworld_tasks.py')
    shutil.copy2(__file__, output/'evidence/publish_metaworld_screen.py')
    if interpretation:
        shutil.copy2(interpretation_path, output/'evidence/interpretation.json')
    for task in tasks:
        task_name = task['task']
        cells = []
        for episode in task['episodes']:
            seed = episode['seed']
            source = project/episode['video_path']
            destination = output/'videos'/f'{task_name}-{seed}.mp4'
            shutil.copy2(source, destination)
            assert digest(source) == digest(destination) == episode['video_sha256']
            count = video_frames(source)
            assert count == episode['episode_length'], (task_name,seed,count,episode['episode_length'])
            capture = cv2.VideoCapture(str(source))
            samples=[]
            for index in (0, count//2, count-1):
                capture.set(cv2.CAP_PROP_POS_FRAMES,index)
                ok, frame = capture.read()
                assert ok
                small = cv2.resize(frame,(240,240))
                small = cv2.copyMakeBorder(small,32,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
                cv2.putText(small,f'{seed} {"OK" if episode["success"] else "FAIL"} f={index}/{count}',
                            (5,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1,cv2.LINE_AA)
                samples.append(small)
            capture.release()
            cells.append(np.hstack(samples))
            cell_source = run/'episodes'/task_name/str(seed)
            target = output/'evidence/episodes'/task_name/str(seed)
            target.mkdir(parents=True)
            for name in ('audit.json','steps.json','manifest.json','exit.json'):
                shutil.copy2(cell_source/name,target/name)
            shutil.copy2(cell_source/'upstream/eval_info.json',target/'eval_info.json')
            shutil.copy2(run/f'{task_name}-{seed}.log',target/'runtime.log')
        cv2.imwrite(str(output/'contacts'/f'{task_name}.jpg'),np.vstack(cells))

    baseline=json.loads((project/'results/single_camera_metaworld/comparison-selected.json').read_text())
    b=baseline['conditions']['no_padding']
    lengths=[video_frames(project/e['no_padding']['video_path']) for e in baseline['paired_episodes']]
    base=dict(task='push-v3 (existing)', success_count=b['success_count'], success_rate=b['success_rate'],
              mean_return=b['mean_return'], mean_episode_length=statistics.fmean(lengths),
              wilson_95=b['wilson_95'], episode_lengths=lengths)
    all_rows=[base,*tasks]
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig, ax=plt.subplots(figsize=(10,5.3),layout='constrained')
    for i,t in enumerate(all_rows):
        rate=t['success_rate']*100
        lo,hi=[v*100 for v in t['wilson_95']]
        ax.barh(i,rate,color='#9ca3af' if i==0 else '#0f8b8d')
        # Wilson bounds can be 1 - epsilon at perfect observed success.
        ax.errorbar(rate,i,xerr=[[max(0.,rate-lo)],[max(0.,hi-rate)]],fmt='none',ecolor='#17253d',capsize=5)
        ax.text(102,i,f'{t["success_count"]}/10',va='center',weight='bold')
    ax.set(yticks=range(len(all_rows)),yticklabels=[t['task'] for t in all_rows],
           xlim=(0,112),xticks=range(0,101,20),xlabel='Success rate (%) · error bars: Wilson 95% interval',
           title='Synchronized one-camera task screen · frozen SmolVLA')
    ax.axvline(90,linestyle='--',color='#dc6a3b',label='90% screening target')
    ax.invert_yaxis();ax.legend(loc='lower left')
    fig.savefig(output/'plots/success.svg'); fig.savefig(output/'plots/success.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.3),layout='constrained')
    ax.boxplot([t['episode_lengths'] for t in all_rows],vert=False,tick_labels=[t['task'] for t in all_rows],showmeans=True)
    ax.set(xlabel='Environment steps (existing push: saved video frame counts)',
           title='Episode lengths · successes terminate early · horizon 500')
    ax.invert_yaxis();fig.savefig(output/'plots/lengths.svg');fig.savefig(output/'plots/lengths.png',dpi=160);plt.close(fig)
    table=['| Task | Success | Mean return | Mean episode length | Notes |',
           '|---|---:|---:|---:|---|']
    for t in all_rows:
        note='Existing baseline, unchanged; lengths from videos' if t is base else (
            'Meets 90% screen' if t['success_count']>=9 else 'Below 90% screen')
        if t is not base:
            note += '; ' + interpretation.get('task_notes', {}).get(t['task'], '')
        table.append(f'| {t["task"]} | {t["success_count"]}/10 ({t["success_rate"]:.0%}) | {t["mean_return"]:.3f} | {t["mean_episode_length"]:.1f} | {note} |')
    report=['# Meta-World synchronized task screening','',
            '[Open browser report and all rollout videos](index.html)','',
            'All 60 rollouts have MP4 recordings from the fixed external camera (not a robot-mounted camera). The gallery defaults to 0.25× playback for inspection; the source files retain the evaluator’s 80 fps encoding. Playback speed does not alter the experiment. Upstream videos include the initial frame and omit the final post-step/autoreset frame; success is determined from the recorded environment flags, not the last saved video frame.','',
            '## Comparison','',*table,'',
            'Intervals are shown in the chart. Ten seeds per task are an exploratory screen, not a reliability certification. Selecting the best of several tasks introduces selection optimism; confirm the chosen task on new seeds before interpreting delay effects. Returns are task-specific and are not used to rank tasks.','',
            '## Recommendation and limitations','',
            *[p+'\n' for p in interpretation.get('recommendation', ['Interpretation pending video review.'])],
            '## Failure observations','',
            *[p+'\n' for p in interpretation.get('failure_analysis', [])],
            '## Protocol','',
            'Six candidates were fixed before observing outcomes: reach, drawer-open, drawer-close, button-press-topdown, door-open, and window-open. Each uses seeds 1000–1009, one independent process per seed, batch size one, synchronous environments, CUDA, `empty_cameras=0`, and the unchanged frozen checkpoint and preprocessing. No temporal delay was introduced. First attempts count; no failed rollout is retried or excluded.','',
            'The camera is the fixed external `corner2` view. Every model call is audited for one real `[1,3,512,512]` image with a true mask, no placeholders, state `[1,4] → [1,32]`, language tokens without task ID, and CUDA parameters/inputs. Actual lengths come from a transparent environment step hook, with matching video frame counts. Raw step success/reward signals are cross-checked against upstream output. Initial image/state hashes are recorded for every seed; this single-condition screen does not retry based on canonical image hashes.','',
            'Checkpoint: `cd6778d2cfa724c1bf5fc637490548e54d81dc4c`; LeRobot: `5aa74557f84c54d4b458f8b9643c5aa2982acfed`; VLM: `7b375e1b73b11138ff12fe22c8f2822d8fe03467`. Meta-World 3.0.0; Python 3.12.13; torch 2.11.0+cu128. Exact dependencies and input pins are in `evidence/`.','',
            'Candidate support is established from the pinned evaluator task map and the associated MT50 metadata prompts. The [official checkpoint card](https://huggingface.co/lerobot/smolvla_metaworld) identifies MT50 as its training dataset. The checkpoint does not record the training dataset revision; current metadata is provenance only.','',
            '## Per-seed results','']
    cards=[]
    for t in tasks:
        report += [f'### {t["task"]}','', '| Seed | Success | Return | Steps | Video |', '|---:|:---:|---:|---:|---|']
        videos=[]
        for e in t['episodes']:
            src=f'videos/{t["task"]}-{e["seed"]}.mp4'
            outcome='Success' if e['success'] else 'Failure'
            report.append(f'| {e["seed"]} | {outcome} | {e["return"]:.3f} | {e["episode_length"]} | [Watch]({src}) |')
            videos.append(f'<article><h3>Seed {e["seed"]} · {outcome}</h3><p>{e["episode_length"]} steps · return {e["return"]:.3f}</p><video controls preload="none" src="{src}"></video><a href="{src}">Open MP4</a></article>')
        report += ['', 'Warnings: checkpoint declares 6D state, but live and saved-normalizer state is 4D; upstream uses a default job name and emits a `torch_dtype` deprecation notice. These are recorded, not suppressed; full per-episode logs are in `evidence/episodes/`. Runtime execution errors: '+str(t['execution_errors'])+'.', '']
        cards.append(f'<section><h2>{t["task"]}: {t["success_count"]}/10</h2><p>Mean return {t["mean_return"]:.3f}; mean length {t["mean_episode_length"]:.1f} steps.</p><details><summary>Show all 10 rollout videos</summary><div class="grid">{"".join(videos)}</div></details><p><a href="contacts/{t["task"]}.jpg">Contact sheet: first, middle, final frame for every seed</a></p></section>')
    report += ['## Reproduction','', 'From the validated worktree:', '', '```bash',
               'PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python scripts/screen_metaworld_tasks.py --run-id YOUR_NEW_RUN_ID',
               '```','', 'The runner verifies input hashes before and after evaluation, saves literal subprocess commands/environment, and checks that the existing push report/evidence files are byte-for-byte unchanged. Full raw logs live under `artifacts/metaworld/task-screening/'+run.name+'/`.','']
    (output/'report.md').write_text('\n'.join(report))
    interpretation_html = '<section><h2>Recommendation and limitations</h2>'+''.join(
        '<p>'+html.escape(p)+'</p>' for p in interpretation.get('recommendation', []))+'</section>'
    table_html='<table><thead><tr><th>Task</th><th>Success</th><th>Mean return</th><th>Mean steps</th></tr></thead><tbody>'+''.join(f'<tr><td>{t["task"]}</td><td>{t["success_count"]}/10</td><td>{t["mean_return"]:.3f}</td><td>{t["mean_episode_length"]:.1f}</td></tr>' for t in all_rows)+'</tbody></table>'
    (output/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Meta-World task screening</title><style>
    body{font:16px/1.6 system-ui,sans-serif;color:#17253d;background:#f6f3ec;max-width:1150px;margin:auto;padding:30px}h1{font-size:42px;line-height:1.15}section,header{background:white;padding:24px;margin:20px 0;border-radius:16px}a{color:#067a7c}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px}video,img{width:100%;height:auto}article{padding:12px;background:#f5f8fa;border-radius:12px}summary{cursor:pointer;font-weight:700;padding:14px}h3{margin:4px 0}p{margin:8px 0}.note{border-left:4px solid #e46d3c;padding:15px;background:#fff5e9}</style>
    <header><h1>Find a stronger synchronized baseline</h1><p>Frozen SmolVLA · one external camera · no padding · no temporal delay</p><p><a href="report.md">Detailed report</a> · <a href="evidence/comparison.json">Full comparison data</a></p><label>Video inspection speed <select id="speed"><option value="0.25" selected>0.25×</option><option value="0.5">0.5×</option><option value="1">1× (encoded 80 fps)</option></select></label><p>Playback speed is viewing-only. The camera is fixed externally, not mounted on the robot.</p></header>
    <section><h2>Ten fixed seeds per task</h2>'''+table_html+'''<p class="note">This is exploratory task selection. Success reliability takes priority over reward. Confirm the chosen task on fresh seeds before drawing delay conclusions.</p><img src="plots/success.svg" alt="Task success with Wilson intervals"><img src="plots/lengths.svg" alt="Episode-length distributions"></section>'''+interpretation_html+''.join(cards)+'''<section><h2>Verified input contract</h2><p>Every accepted episode has one real model image, no placeholder cameras, CUDA model/input evidence, recorded initial hashes, raw per-step rewards and success flags, and a saved video. Existing push-v3 results were not rerun or modified.</p></section><script>const speed=document.getElementById('speed');const videos=document.querySelectorAll('video');function setSpeed(){videos.forEach(v=>v.playbackRate=Number(speed.value));}speed.addEventListener('change',setSpeed);videos.forEach(v=>v.addEventListener('loadedmetadata',setSpeed));setSpeed();</script></html>''')
    print(json.dumps({'output':str(output),'videos':len(list((output/'videos').glob('*.mp4'))), 'push_mean_video_frames':base['mean_episode_length']},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    publish(Path(__file__).resolve().parents[1],args.run.resolve(),args.output.resolve())
