"""Render and validate held-out audit action replays; no policy sampling or training."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'lab/src'))
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studies.reward_design.locomotion2d.efficiency_transfer.environment import MeasuredA2

RAW = ROOT / 'runs/locomotion2d-protection-ablation/audit'
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / 'runs/locomotion2d-protection-ablation/videos'
FONT = 'C:/Windows/Fonts/meiryo.ttc'
LABELS = {
    'R': '効率化前の歩行方策', 'G0': '固定重み 0.1', 'G1': '固定重み 0.3',
    'G2': '余裕制御 ≤0.3・棄却なし', 'G3': '余裕制御 ≤0.3・棄却あり',
    'G4': '余裕制御 ≤1.0・棄却なし', 'G5': '余裕制御 ≤1.0・棄却あり',
}
COLORS = {'R':'#64748b','G0':'#0891b2','G1':'#2563eb','G2':'#0d9488',
          'G3':'#059669','G4':'#d97706','G5':'#7c3aed'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def font(size):
    return ImageFont.truetype(FONT, size)


class Replay:
    def __init__(self, method, seed, episode):
        self.method, self.seed, self.episode = method, seed, episode
        pool = f'{method}-seed{seed}' + ('' if method == 'R' else '-final')
        self.folder = RAW / pool
        self.meta = json.loads((self.folder / 'audit.json').read_text())
        with np.load(self.folder / 'traces.npz') as data:
            ids = np.flatnonzero(data['episode'] == episode)
            ids = ids[np.argsort(data['step'][ids])]
            self.data = {k: data[k][ids] for k in ['step','action','features','ends']}
        assert np.array_equal(self.data['step'], np.arange(len(ids)))
        assert len(ids) <= 500 and self.data['ends'][-1].any()
        self.env = MeasuredA2(dict(command_range=[1.,1.], episode_seconds=10., initial_joint_noise=.05))
        self.env.reset(self.meta['reset_seed'] + episode)
        self.index = 0
        self.error = 0.
        self.torque = self.work = 0.
        self.features = np.zeros(12)

    def advance(self):
        if self.index == len(self.data['step']):
            return
        _, _, term, trunc, info = self.env.step_detailed(self.data['action'][self.index])
        r = info['raw_reward_terms']
        got = np.array([info['motor_torque_square'],info['mechanical_abs_work'],r['torques']*.02,
                        r['dof_acc']*.02,r['action_rate']*.02,info['forward_velocity'],info['world_velocity'],
                        info['pitch'],info['position'],r['tracking_lin_vel']*.02,
                        (info['forward_velocity']-1.)**2,(info['world_velocity']-1.)**2])
        expected = self.data['features'][self.index]
        self.error = max(self.error, float(np.max(abs(got-expected))))
        np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-7)
        assert np.array_equal([term,trunc], self.data['ends'][self.index])
        self.features = got
        self.torque += got[0]
        self.work += got[1]
        self.index += 1

    def panel(self, width=480, height=400):
        canvas = Image.new('RGB',(width,height),'#ffffff')
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0,0,width,6),fill=COLORS[self.method])
        draw.text((14,12),f'{self.method}  {LABELS[self.method]}',font=font(18),fill='#14243c')
        scene = Image.fromarray(self.env.render(width=width,height=height-132,pixels_per_meter=150.))
        canvas.paste(scene,(0,47))
        t = self.index * .02
        draw.text((14,height-78),f't={t:4.2f}s   前進 {self.features[8]:5.2f}m   速度 {self.features[6]:4.2f}m/s',font=font(16),fill='#334155')
        draw.text((14,height-52),f'トルク²積分 {self.torque:,.0f}   絶対仕事 {self.work:,.0f}J',font=font(16),fill='#334155')
        if self.index == len(self.data['step']):
            fell = bool(self.data['ends'][-1,0])
            success = not fell and self.features[8] >= 5 and np.sqrt(self.data['features'][:,10].mean()) <= .5
            text = '転倒・終了後は静止表示' if fell else ('10秒完走・歩行成功' if success else '10秒終了・成功条件未達')
            draw.text((14,height-26),text,font=font(16),fill='#b91c1c' if fell else '#047857')
        draw.line((0,height-1,width,height-1),fill='#cbd5e1')
        return canvas

    def proof(self):
        return dict(method=self.method,seed=self.seed,episode=self.episode,steps=self.index,
                    expected_steps=len(self.data['step']),max_feature_error=self.error,
                    reset_seed=self.meta['reset_seed']+self.episode,
                    checkpoint_sha256=self.meta['checkpoint_sha256'],
                    trace_sha256=sha(self.folder/'traces.npz'))


def render(name, cases, methods, overview=False, trial=False, selected=False):
    width, height = (1920,900) if overview else (1440,570)
    filename = OUTPUT / name
    proofs=[]
    writer=imageio.get_writer(str(filename),fps=25,codec='libx264',quality=7,
                             macro_block_size=2,ffmpeg_params=['-preset','fast','-movflags','+faststart'])
    frames=0
    try:
        for seed,episode in cases:
            replays=[Replay(m,seed,episode) for m in methods]
            try:
                for frame in range(25 if trial else 250):
                    for replay in replays:
                        replay.advance(); replay.advance()
                    im=Image.new('RGB',(width,height),'#edf2f7');d=ImageDraw.Draw(im)
                    d.text((20,10),'A2 平地歩行  |  性能保護付き効率化の比較',font=font(25),fill='#14243c')
                    caption=f'seed {seed} / 評価episode {episode}  |  確率的Actorの保存済み評価行動  |  実時間1倍'
                    d.text((20,49),caption,font=font(17),fill='#475569')
                    for i,replay in enumerate(replays):
                        x=(i%4)*480 if overview else i*480
                        y=82+(i//4)*400 if overview else 90
                        im.paste(replay.panel(),(x,y))
                    if overview:
                        d=ImageDraw.Draw(im)
                        d.text((1455,515),'同じ初期条件・同じ評価番号',font=font(21),fill='#14243c')
                        for j,line in enumerate(['全10seedのうちseed100 / episode0','初期技能は全seedで独立判定済み','R: 効率化前 / G0–G5: 後半128更新','カメラは各機体を追従します','数値はこの1エピソードの累積値','絶対機械仕事 ≠ 電力消費','転倒後はリセットせず静止表示']):
                            d.text((1455,558+j*36),line,font=font(17),fill='#475569')
                    else:
                        d=ImageDraw.Draw(im)
                        note='診断例：G4が転倒しG1・G5が成功した最初の評価例（性能代表値ではありません）' if selected else '選択規則：seed100〜109のepisode0を順に表示。良好例だけを選んだ動画ではありません。'
                        d.text((20,505),note,font=font(18),fill='#7c2d12' if selected else '#334155')
                        d.text((20,536),'絶対機械仕事は電力消費ではありません。カメラは各機体を追従。転倒後は静止表示。',font=font(16),fill='#475569')
                    writer.append_data(np.asarray(im));frames+=1
                    if frame==min(124,24 if trial else 124) and seed==cases[0][0]:
                        im.save(OUTPUT/filename.with_suffix('.jpg').name,quality=90)
                proofs.extend(r.proof() for r in replays)
            finally:
                for r in replays:r.env.close()
            print(f'{name}: seed{seed} episode{episode} complete',flush=True)
    finally:
        writer.close()
    reader=imageio.get_reader(str(filename))
    try:
        assert reader.count_frames()==frames
        assert abs(reader.get_meta_data()['fps']-25)<1e-6
        assert reader.get_data(frames-1).shape[:2]==(height,width)
    finally:reader.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(filename),'-f','null','-'],check=True,capture_output=True)
    return dict(file=name,frames=frames,duration_seconds=frames/25,width=width,height=height,
                sha256=sha(filename),decoder_ok=True,replays=proofs)


def diagnostic_case():
    with (HERE.parent/'results/episodes.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    lookup={(r['method'],int(r['seed']),int(r['episode'])):r for r in rows if r['endpoint']=='final'}
    for seed in range(100,110):
        for episode in range(128):
            if lookup['G4',seed,episode]['fall']=='True' and all(lookup[m,seed,episode]['success']=='True' for m in ['G1','G5']):
                return seed,episode
    raise RuntimeError('No diagnostic case meets the preregistered display rule')


def main():
    global OUTPUT
    parser=argparse.ArgumentParser();parser.add_argument('--trial',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args=parser.parse_args()
    OUTPUT=args.output_dir.resolve();OUTPUT.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    if args.trial:
        videos=[render('trial.mp4',[(100,0)],['G1','G4','G5'],trial=True)]
    else:
        videos=[render('overview.mp4',[(100,0)],['R','G0','G1','G2','G3','G4','G5'],overview=True),
                render('all_seeds.mp4',[(s,0) for s in range(100,110)],['G1','G4','G5']),
                render('diagnostic.mp4',[diagnostic_case()],['G1','G4','G5'],selected=True)]
    proof=dict(complete=True,mode='trial' if args.trial else 'full',seconds=time.perf_counter()-start,
               device='CPU Box2D replay; no neural inference or training',parallelism=1,
               encoder=imageio_ffmpeg.get_ffmpeg_version(),videos=videos,
               verified_replays=sum(len(v['replays']) for v in videos),
               max_feature_error=max(r['max_feature_error'] for v in videos for r in v['replays']))
    if not args.trial:assert all(r['steps']==r['expected_steps'] for v in videos for r in v['replays'])
    (OUTPUT/('trial.json' if args.trial else 'provenance.json')).write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(json.dumps(dict(seconds=proof['seconds'],verified_replays=proof['verified_replays'],max_feature_error=proof['max_feature_error'])),flush=True)


if __name__=='__main__':main()
