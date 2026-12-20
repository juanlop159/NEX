"""Paired pose-matched shape diagnostics for frozen Lumen takes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1]/'tools/lumen/rasgos.nex'
CAST = ('ines', 'ciro', 'nai', 'luz', 'vera', 'ubuntu')


def oracle(gallery, query):
    """Independent complex-plane normalization in double precision."""
    def shape(rows):
        z = rows[..., 1::2].astype(float) + 1j*rows[..., 2::2]
        a, b = z[..., :6].mean(-1), z[..., 6:12].mean(-1)
        return 100*((z-a[..., None])/(b-a)[..., None]-.5)
    delta = np.abs(query[:, None, None, 0].astype(float)-gallery[None, ..., 0])
    slots = delta.argmin(-1)
    refs = shape(gallery)[np.arange(len(gallery)), slots]
    d = np.abs(shape(query)[:, None]-refs)**2
    regions = [d[..., a:b].mean(-1) for a,b in [(0,12),(12,20),(20,34)]]
    return np.stack([slots, *np.sqrt(regions), np.sqrt(np.mean(regions, axis=0))], axis=-1).astype('<f4')


def measure(nex, gallery, query, mode='run'):
    gallery, query = (np.asarray(a, dtype='<f4') for a in (gallery, query))
    count, views, stride = gallery.shape
    assert stride == 69 and query.shape == (len(query), stride)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work/'landmarks.f32').write_bytes(gallery.tobytes()+query.tobytes())
        subprocess.run([nex, mode, SCRIPT, str(views),str(count),str(len(query))],
                       check=True, cwd=work, timeout=90)
        scores = np.fromfile(work/'scores.f32', '<f4').reshape(len(query), count, 5)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(scores, oracle(gallery, query))
    return scores


def fixture(nex):
    # Synthetic, exactly representable similarities. Equal pose gaps
    # select the earliest view. A duplicate subject cannot be a win.
    xy = np.array([[x,y] for x in (6,30) for y in range(6)] + [[16,11]]*8 + [[12,17]]*14)
    moved = xy @ [[0,2],[-2,0]] + [120,40]
    altered = xy.copy()
    altered[20:, 0] += 2
    def row(yaw, points):
        return [yaw,*points.ravel()]
    gallery = [[row(0,xy), row(10,altered)], [row(0,altered), row(10,xy)]]
    queries = [row(5,moved), row(10,xy), row(0,altered)]
    for mode in ('run','interpret'):
        scores = measure(nex, gallery, queries, mode)
        assert scores[0,0,0] == 0 and not scores[0,0,1:].any()
        assert scores[1,0,0] == 1 and scores[1,0,3] > 8 and not scores[1,0,1:3].any()
        assert list(scores[:,:,-1].argmin(1)) == [0,1,1]
        assert not matches(scores[:,[0,0],-1],0).any()
        for bad in [row(0, np.zeros_like(xy)), row(91, xy)]:
            try:
                measure(nex, gallery, [bad], mode)
            except subprocess.CalledProcessError:
                continue
            raise AssertionError('invalid projection accepted')


def matches(distance, target):
    return distance[:,target] < np.delete(distance,target,axis=1).min(1)


def stages(wet=False,sight=False):
    assert not (wet and sight)
    if sight:
        return ('eyes','wet','sight')
    return ('eyes','emitter','wet') if wet else ('eyes','lens','emitter')


def collect(folders, take, medium, wet=False,sight=False):
    from lumen_pupil_motion import inspect, schedule, obs
    root = SCRIPT.parent/'measurements'
    tags = stages(wet,sight)[1:] if wet or sight else ('cornea','emitter')
    records = [json.loads((root/tag/f'{take}-{medium}.json').read_bytes()) for tag in tags]
    assert all(d['take']==take and d['medium']==medium for d in records)
    assert records[0]['observed'][0] == records[1]['observed'][0]
    docs, proofs = zip(*(inspect(folder/take/'turn') for folder in folders))
    links=[d['identity']['continuity'] for d in docs]
    assert [bool(a.get('wet')) for a in links]==[False,sight,wet or sight]
    assert [a.get('fixation') for a in links]==[None,None,
            dict(start=-1,stop=-1,reflection=100) if sight else None]
    mask = schedule(docs[:2], proofs[0])
    assert np.array_equal(mask, schedule(docs[::2], proofs[0]))
    select = np.flatnonzero(mask)
    assert len(select)==132 and select[71]<82 and select[72]==146 and select[-1]==210
    for index, record in enumerate(records, 1):
        assert record['video']==[proofs[i]['film'] for i in (0,index)]
        assert record['observed']==[proofs[i][medium] for i in (0,index)]
        assert [r[:2] for r in record['rows']]==list(map(list,enumerate(mask)))
    blocks = []
    for doc, folder in zip(docs, folders):
        file = 'obs.jsonl' if medium=='png' else 'decoded.jsonl'
        faces = obs(folder/take/'turn'/file)
        assert sorted(faces)==list(range(280))
        rows = []
        for k in select:
            face = faces[k]
            assert face, (take, medium, k)
            row = [doc['frames'][k]['yaw']]
            for part,n in [('leftEye',6),('rightEye',6),('nose',8),('outerLips',14)]:
                xy = np.asarray(face[part], float)
                assert xy.shape==(n,2) and np.all((xy>=0)&(xy<=1))
                row.extend((xy*[704,396]).ravel())
            rows.append(row)
        blocks.append(rows)
    return np.array(blocks,dtype='<f4'), select, proofs


def packed(medium,wet=False,sight=False):
    root = SCRIPT.parent/'measurements'
    fixture = root/'shape'
    expected = json.loads((fixture/f'{medium}.json').read_bytes())
    path = fixture/f'{medium}.f32'
    size = 6*3*132*69*4
    assert path.stat().st_size==size
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==expected['sha256']
    rows = np.frombuffer(data,'<f4').reshape(6,3,132,69)
    # Each revision appends its own observations. Keep the original
    # control and the preceding pass, and validate every intermediate hash.
    for tag in (('wet','sight') if sight else ('wet',) if wet else ()):
        study=root/(tag+'-study')
        patch = study/f'{medium}.f32'
        assert patch.stat().st_size==size//3
        new = np.frombuffer(patch.read_bytes(),'<f4').reshape(6,1,132,69)
        rows = np.concatenate([rows[:,::2],new],axis=1)
        expected = json.loads((study/f'{medium}.json').read_bytes())
        assert hashlib.sha256(rows.tobytes()).hexdigest()==expected['sha256']
    assert np.isfinite(rows).all()
    assert np.all((rows[...,1::2]>=0)&(rows[...,1::2]<=704))
    assert np.all((rows[...,2::2]>=0)&(rows[...,2::2]<=396))
    ticks = np.asarray(expected['ticks'])
    assert len(ticks)==132 and len(ticks[ticks<82])==72 and ticks[72]==146
    for take in CAST:
        proof = expected['proof'][take]
        tags = stages(wet,sight)[1:] if wet or sight else ('cornea','emitter')
        for idx,tag in enumerate(tags,1):
            doc = json.loads((root/tag/f'{take}-{medium}.json').read_bytes())
            assert doc['observed']==[proof[i][medium] for i in (0,idx)]
            assert doc['video']==[proof[i]['film'] for i in (0,idx)]
            assert [r[0] for r in doc['rows'] if r[1]]==ticks.tolist()
    return rows, ticks, expected


def report(nex, folders, medium, keep, wet=False,sight=False):
    if folders:
        blocks, masks, proofs = zip(*(collect(folders,n,medium,wet,sight) for n in CAST))
        rows = np.array(blocks)
        ticks = masks[0]
        assert all(np.array_equal(m,ticks) for m in masks)
        evidence = dict(zip(CAST,proofs))
    else:
        rows, ticks, expected = packed(medium,wet,sight)
        evidence = expected['proof']
    assert np.all(rows[...,0]==rows[0,0,:,0])
    out = {}
    if keep:
        np.save(keep/f'{medium}.npy',rows,allow_pickle=False)
    # Freeze every reference on the control. Include each Nai only once.
    matched = None
    for i,name in enumerate(CAST):
        proposals = [*range(5)]
        target = i if i<5 else 2
        proposals[target] = i
        selection = rows[proposals,0,:72]
        query = rows[i,:,72:].reshape(-1,69)
        for variant, bank in [('same',selection), ('cross',selection.copy())]:
            if variant=='cross':
                if name not in ('nai','ubuntu'):
                    continue
                other = 'ubuntu' if name=='nai' else 'nai'
                bank[target] = rows[CAST.index(other),0,:72]
            all_scores = measure(nex,bank,query).reshape(3,60,5,5)
            key = name if variant=='same' else name+'-cross'
            if keep:
                np.save(keep/f'{medium}-{key}.npy',all_scores,allow_pickle=False)
            result = out[key] = {}
            tags = stages(wet,sight)
            for tag,score in zip(tags,all_scores):
                slots = score[:,target,0].astype(int)
                assert np.all(score[:,:,0]==slots[:,None])
                if matched is None:
                    matched = slots
                assert np.array_equal(matched,slots)
                own = score[:,target,1:]
                hits = matches(score[:,:,-1],target)
                rest = matches(np.linalg.norm(score[:,:,2:4].astype(float),axis=2),target)
                ref = np.unique(slots)
                result[tag] = dict(hits=int(hits.sum()), late=int(hits[ticks[72:]>=176].sum()),
                    no_lids=int(rest.sum()), per_view=float(np.mean([hits[slots==j].mean() for j in ref])),
                    rms_mean=own.astype(float).mean(0).tolist(), miss=ticks[72:][~hits].tolist())
    yaw = rows[0,0,:,0]
    result = dict(proof=evidence, cases=out, ticks=ticks.tolist(), reference=ticks[matched].tolist(),
                  yaw_gap=float(np.max(abs(yaw[72:]-yaw[matched]))),
                  sha256=hashlib.sha256(rows.tobytes()).hexdigest())
    if not folders:
        assert result==expected, medium
    return result


def brief(data,wet=False,sight=False):
    # List every new miss, including cases where other fixes mask the loss.
    report = {}
    tags = stages(wet,sight)
    for medium,d in data.items():
        cases = d['cases']
        scores = {}
        for label,names in [('within',CAST),('cross',('nai-cross','ubuntu-cross'))]:
            scores[label] = [sum(cases[n][tag]['hits'] for n in names)
                             for tag in tags]
        loss = {}
        for n,case in cases.items():
            missed = set(case[tags[-1]]['miss'])-set(case['eyes']['miss'])
            if missed:
                loss[n] = sorted(missed)
        report[medium] = dict(**scores,new_miss=loss)
    return report


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--takes',nargs=3,type=Path,metavar=('EYES','PREVIOUS','CANDIDATE'))
    group=p.add_mutually_exclusive_group()
    group.add_argument('--wet',action='store_true',help='compare eyes, emitter, wet instead of eyes, lens, emitter')
    group.add_argument('--sight',action='store_true',help='compare eyes, wet, corrected camera and lights')
    p.add_argument('--keep',type=Path)
    p.add_argument('--details',action='store_true')
    p.add_argument('--gate',action='store_true')
    args = p.parse_args()
    exe = args.nex.resolve()
    if not args.gate:
        fixture(exe)
    if args.keep:
        args.keep.mkdir()
    data = {k:report(exe,args.takes,k,args.keep,args.wet,args.sight) for k in ('png','mp4')}
    short = brief(data,args.wet,args.sight)
    print(json.dumps(data if args.details else short, allow_nan=False, separators=(',',':')))
    if args.gate and any(summary['new_miss'] for summary in short.values()):
        raise SystemExit(3)


if __name__=='__main__':
    main()
