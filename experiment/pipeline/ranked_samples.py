from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from examples import images, ground_truth, root, YOLO, RTDETR

def score(result, *, label_text=None):
    path = Path(result.path)
    height, width = result.orig_shape
    gt = ground_truth(path, width, height, label_text)
    pred = result.boxes.xyxy.cpu().numpy()
    available = set(range(len(gt)))
    pairs = {}
    for idx in result.boxes.conf.argsort(descending=True).tolist():
        if not available:
            break
        box = pred[idx]
        ids = sorted(available)
        targets = gt[ids]
        overlap = np.maximum(0, np.minimum(box[2:], targets[:,2:])-np.maximum(box[:2], targets[:,:2])).prod(axis=1)
        iou = overlap / np.maximum(1e-9, np.prod(box[2:]-box[:2])+np.prod(targets[:,2:]-targets[:,:2],axis=1)-overlap)
        j = int(iou.argmax())
        if iou[j] >= .5:
            pairs[idx] = float(iou[j])
            available.remove(ids[j])
    tp = len(pairs)
    fp, fn = len(pred)-tp, len(gt)-tp
    return dict(image=str(path.relative_to(root)), tp=tp, fp=fp, fn=fn,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1,
                mean_iou=sum(pairs.values())/tp if tp else 0,
                gt=gt.tolist(), pred=pred.tolist(), missed=sorted(available), correct=list(pairs))

def render(rows, name, pct, dest):
    size = 200
    canvas = Image.new('RGB',(848,1260),'#f6f6f2')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',15)
    bold = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',19)
    for col, (title, selected) in enumerate([('TOP 5',rows[:5]),('BOTTOM 5',rows[-5:][::-1])]):
        x=12+col*424
        draw.text((x,6),f'{name} {pct}%  |  {title}',font=bold,fill='black')
        draw.text((x,35),'Ground truth',font=font,fill='black')
        draw.text((x+204,35),'Prediction',font=font,fill='black')
        for rank,row in enumerate(selected,1):
            y=62+(rank-1)*240
            with Image.open(root/row['image']) as src:
                for side,key in enumerate(('gt','pred')):
                    tile=src.convert('RGB')
                    overlay=ImageDraw.Draw(tile)
                    for i,box in enumerate(row[key]):
                        color=('#ffb000' if i in row['missed'] else '#00ea86') if key=='gt' else ('#00ea86' if i in row['correct'] else '#ff4343')
                        overlay.rectangle(box,outline=color,width=3)
                    canvas.paste(tile.resize((size,size)),(x+side*204,y))
            label=Path(row['image']).name.split('.rf.')[0]
            draw.text((x,y+201),f'#{rank} {label}   F1 {row["f1"]:.2f}   IoU {row["mean_iou"]:.2f}',font=font,fill='black')
            draw.text((x,y+219),f'TP {row["tp"]}    FP {row["fp"]}    FN {row["fn"]}',font=font,fill='black')
    canvas.save(dest)

if __name__ == '__main__':
    out=root/'experiment'/'ranked_samples'
    out.mkdir(exist_ok=True)
    for name,cls in [('YOLOv8',YOLO),('RT-DETR',RTDETR)]:
        for pct in (25,50,100):
            model=cls(str(root/'experiment'/name/'runs'/f'train_{pct}'/'weights'/'best.pt'))
            rows=[score(model.predict(path,conf=.25,iou=.70,imgsz=256,device=0,verbose=False)[0]) for path in images]
            rows.sort(key=lambda r:(-r['f1'],-r['mean_iou'],r['fp']+r['fn'],r['image']))
            assert len(rows)==134 and len({r['image'] for r in rows})==134
            base=out/f'{name}_{pct}'
            render(rows, name, pct, base.with_suffix('.jpg'))
            base.with_suffix('.json').write_text(json.dumps(rows),encoding='utf8')
            print(name,pct,[(r['f1'],r['tp']) for r in [rows[0],rows[4],rows[-1]]],flush=True)
