"""Phase 1 reference measurements only; not a Task A or Task B solution."""
from pathlib import Path
import cv2,numpy as np,json,struct
R=Path(__file__).resolve().parents[2]
A=R/'Task_A:'; E=R/'evaluation/task_a/inspection'; D=R/'documentation/inspection'

def frame(path,index):
    c=cv2.VideoCapture(str(path)); c.set(cv2.CAP_PROP_POS_FRAMES,index); ok,f=c.read(); c.release()
    if not ok: raise RuntimeError((path,index))
    return f

sample=frame(A/'part_a_sample.avi',0)
talk=frame(A/'talking.mp4',0)
# Compare a small set of visually observed overlay rectangles against every talking frame.
talks=[]
c=cv2.VideoCapture(str(A/'talking.mp4'))
while True:
    ok,f=c.read()
    if not ok:break
    talks.append(cv2.resize(f,(100,72)).astype(np.float32))
c.release(); talks=np.stack(talks)
comparisons=[]
for i in [0,1,29,100,163,408,463,464,465,466,500,700,815,816,929,930,931,1000,1033]:
    f=frame(A/'part_a_sample.avi',i)
    roi=cv2.resize(f[10:190,10:260],(100,72)).astype(np.float32)
    errors=np.abs(talks-roi).mean(axis=(1,2,3)); best=int(errors.argmin())
    row={'sample_frame':i,'best_talking_frame':best,'best_mae':float(errors[best]),'modulo465_mae':float(errors[i%465]),'hold_last_mae':float(errors[min(i,464)])}
    comparisons.append(row)
    if i in [464,465,466,929,930,931,1033]: cv2.imwrite(str(E/'frames'/f'sample_boundary_{i:06d}.png'),f)
print('TALKING_MATCHES',json.dumps(comparisons,indent=2))
end=[]
for idx in [0,1,30,60,190,598]:
    s=frame(A/'part_a_sample.avi',1034+idx); e=frame(A/'endscreen.mp4',idx)
    mae=float(np.abs(s.astype(np.float32)-e.astype(np.float32)).mean())
    end.append({'sample_frame':1034+idx,'end_frame':idx,'mae':mae})
    if idx in [0,1,30,60]:cv2.imwrite(str(E/'frames'/f'sample_boundary_{1034+idx:06d}.png'),s)
print('END_MATCHES',json.dumps(end,indent=2))

# Watermark transparency and candidate placements observed from the sample.
wm=[]
for n in [1,2]:
    im=cv2.imread(str(A/f'watermark{n}.png'),-1); a=im[:,:,3]; ys,xs=np.where(a>0)
    wm.append({'name':f'watermark{n}.png','visible_alpha_bbox_xyxy':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],'transparent_fraction':float(np.mean(a==0))})
print('WATERMARKS',json.dumps(wm,indent=2))

# Align the supplied seven reference images to their source page; no paragraph detection is performed.
p=cv2.imread(str(R/'Task_B:/Converted Paper (8)/008.png'),0)
refs=[]
for i in range(1,8):
    ref=cv2.imread(str(R/f'Task_B:/Sample outputs from 008.png/paragraph {i}.png'),0)
    match=cv2.matchTemplate(p,ref,cv2.TM_SQDIFF_NORMED)
    mn,mx,loc,_=cv2.minMaxLoc(match); x,y=loc;h,w=ref.shape
    crop=p[y:y+h,x:x+w]
    row={'reference':i,'best_bbox_xyxy':[x,y,x+w,y+h],'normalised_sqdiff':mn,'mae':float(np.abs(crop.astype(np.float32)-ref.astype(np.float32)).mean()),'equal_pixels_fraction':float(np.mean(crop==ref))}
    refs.append(row)
print('REFERENCE_MATCHES',json.dumps(refs,indent=2))
(D/'reference_alignment.json').write_text(json.dumps({'talking_overlay_candidate_xywh':[10,10,250,180],'talking':comparisons,'end':end,'watermarks':wm,'paragraph_reference_matches':refs},indent=2)+'\n')

# Inspect ISO BMFF and RIFF container headers with Python's standard library.
def boxes(data,start,end):
    p=start
    while p+8<=end:
        size,kind=struct.unpack_from('>I4s',data,p);header=8
        if size==1:
            size=struct.unpack_from('>Q',data,p+8)[0];header=16
        elif size==0:size=end-p
        if size<header or p+size>end:break
        yield kind,p+header,p+size
        p+=size

def children(data,start,end,kind):return [(s,e) for k,s,e in boxes(data,start,end) if k==kind]
container=[]
for path in sorted(A.glob('*.mp4')):
    b=path.read_bytes();tracks=[]
    for ms,me in children(b,0,len(b),b'moov'):
      for ts,te in children(b,ms,me,b'trak'):
       for ds,de in children(b,ts,te,b'mdia'):
        hs,he=children(b,ds,de,b'hdlr')[0];kind=b[hs+8:hs+12].decode('ascii')
        md,mdend=children(b,ds,de,b'mdhd')[0];v=b[md]; offset=20 if v else 12
        scale=struct.unpack_from('>I',b,md+offset)[0];dur=struct.unpack_from('>Q' if v else '>I',b,md+offset+4)[0]
        row={'handler':kind,'timescale':scale,'duration_ticks':dur,'duration_seconds':dur/scale}
        for ns,ne in children(b,ds,de,b'minf'):
         for ss,se in children(b,ns,ne,b'stbl'):
          for cs,ce in children(b,ss,se,b'stsd'):
           row['sample_entry']=b[cs+12:cs+16].decode('ascii',errors='replace')
          for cs,ce in children(b,ss,se,b'stts'):
           count=struct.unpack_from('>I',b,cs+4)[0]; entries=[struct.unpack_from('>II',b,cs+8+8*i) for i in range(count)]
           row['sample_count_from_stts']=sum(n for n,d in entries);row['unique_sample_deltas']=sorted(set(d for n,d in entries))
        tracks.append(row)
    container.append({'file':path.name,'tracks':tracks})
path=A/'part_a_sample.avi';b=path.read_bytes();streams=[]
def riff_chunks(start,end):
    p=start
    while p+8<=end:
        typ=b[p:p+4];sz=struct.unpack_from('<I',b,p+4)[0];d=p+8
        if d+sz>end:break
        if typ==b'LIST': riff_chunks(d+4,d+sz)
        elif typ==b'strh':
            streams.append({'type':b[d:d+4].decode('ascii'),'handler':b[d+4:d+8].decode('ascii',errors='replace'),'scale':struct.unpack_from('<I',b,d+20)[0],'rate':struct.unpack_from('<I',b,d+24)[0],'length':struct.unpack_from('<I',b,d+32)[0]})
        p=d+sz+(sz%2)
if b[:4]==b'RIFF':riff_chunks(12,min(len(b),8+struct.unpack_from('<I',b,4)[0]))
container.append({'file':path.name,'streams':streams})
(D/'container_metadata.json').write_text(json.dumps(container,indent=2)+'\n')
print('CONTAINER',json.dumps(container,indent=2))
