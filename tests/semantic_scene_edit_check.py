"""Independent identity-guarded transport and exact edit preservation tests."""
import argparse,json,math,pathlib,shutil,struct,subprocess,tempfile,zlib
from semantic_scene_check import fixture,rgb,ROOT,TOOL

def png(path,w,h,pixels):
    def chunk(tag,data):return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    raw=b''.join(b'\0'+pixels[y*w*3:(y+1)*w*3] for y in range(h))
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))

def transport(previous,old,new,flow,w,h):
    out=bytearray(w*h*3);mask=bytearray([255])*(w*h*3);known=0
    for i in range(w*h):
        a=3*i;dx,dy,v=flow[a:a+3]
        x=math.floor(i%w-(dx-128)/4+.5);y=math.floor(i//w-(dy-128)/4+.5)
        if v==255 and new[a]!=0 and 0<=x<w and 0<=y<h:
            b=3*(y*w+x)
            if old[b]==new[a]:out[a:a+3]=previous[b:b+3];mask[a:a+3]=bytes(3);known+=1
    return bytes(out),bytes(mask),known

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    j=fixture();w,h=j['width'],j['height']
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/'scene.json').write_text(json.dumps(j))
        def run(backend,tool,mode):return subprocess.run([str(exe),backend,str(ROOT/'tools'/tool),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
        p=run('run',TOOL.name,0);assert p.returncode==0,p.stderr
        for a,b in [('frame_000.png','previous.png'),('id_000.png','previous-id.png'),('id_001.png','current-id.png'),('motion_001.png','motion.png'),('frame_001.png','reference.png'),('id_001.png','id.png')]:shutil.copyfile(d/a,d/b)
        prev,old,new,flow,ref=[rgb(d/x,w,h) for x in ('previous.png','previous-id.png','current-id.png','motion.png','reference.png')]
        candidate=bytes(255-x for x in ref);png(d/'candidate.png',w,h,candidate)
        (d/'selection.json').write_text('{"ids":[1,2]}')
        moved,repair,known=transport(prev,old,new,flow,w,h)
        edit=bytearray(ref);mask=bytearray(len(ref));selected=0
        for i in range(0,len(ref),3):
            if new[i] in (1,2):edit[i:i+3]=candidate[i:i+3];mask[i:i+3]=bytes([255])*3;selected+=1
        assert 0<known<w*h and 0<selected<w*h
        suites=[('creator_scene_condition.nex',('transported.png','repair.png'),(moved,repair),dict(schema='nex-scene-condition/1',known_pixels=known,repair_pixels=w*h-known)),('creator_scene_edit.nex',('edited.png','edit-mask.png'),(bytes(edit),bytes(mask)),dict(schema='nex-scene-edit/1',selected_pixels=selected,preserved_pixels=w*h-selected))]
        for tool,names,want,manifest in suites:
            routes=[]
            for backend in ('run','interpret'):
                for name in names:(d/name).unlink(missing_ok=True)
                p=run(backend,tool,-1);assert p.returncode==0,p.stderr
                assert json.loads(p.stdout)==manifest and not any((d/n).exists() for n in names)
                p=run(backend,tool,0);assert p.returncode==0,p.stderr
                assert json.loads(p.stdout)==manifest and tuple(rgb(d/n,w,h) for n in names)==want
                routes.append([(d/n).read_bytes() for n in names])
            assert routes[0]==routes[1]
        for backend in ('run','interpret'):
            for n in ('edited.png','edit-mask.png','transported.png','repair.png'):(d/n).unlink(missing_ok=True)
            (d/'selection.json').write_text('{"ids":[1,1]}');p=run(backend,'creator_scene_edit.nex',0);assert p.returncode!=0 and not (d/'edited.png').exists()
            damaged=bytearray(flow);damaged[2]=17;png(d/'motion.png',w,h,damaged)
            p=run(backend,'creator_scene_condition.nex',0);assert p.returncode!=0 and not (d/'transported.png').exists()
        print(f'PASS scene conditioning: {known} reused, {w*h-known} repair; edit {selected} selected, {w*h-selected} preserved; 4 PNGs exact across routes, 4 refusals')
if __name__=='__main__':main()
