"""Review common test errors under the official operating points."""
import csv
import sys
from collections import Counter, defaultdict
from PIL import Image, ImageDraw, ImageFont
from ranked_samples import root, score

sys.path.insert(0, str(root / "demo"))
from detect_repeat import base, predict, records

out = base / "repeat/review"
out.mkdir(exist_ok=True)
errors = defaultdict(Counter)
with (out.parent / "capybara_box_errors.csv").open() as stream:
    for r in csv.DictReader(stream):
        errors[r["image"].replace(chr(92), "/")][r["model"], int(r["percent"]), r["error"]] += 1


def number(path):
    return int(path.split("/")[-1].split("_")[0])


common = [p for p in errors if len({k[:2] for k in errors[p]}) == 6]
common.sort(key=lambda p: (-errors[p].total(), number(p)))
paths = common + sorted([p for p in errors if number(p) in (16,632)], key=number)
print([(number(p),errors[p].total()) for p in paths],flush=True)
font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",16)
sheets = {p: Image.new("RGB",(4*256,2*286),"#f4f6fb") for p in paths}
table = []
for i, (name,pct) in enumerate(records):
    for p in paths:
        result = predict(name,pct,str(root/p))
        row = score(result)
        assert all(row[k.lower()] == errors[p][name,pct,k] for k in ("FP","FN"))
        table.append([number(p),name,pct,row["tp"],row["fp"],row["fn"],p])
        sheet = sheets[p]
        for slot in ([0,1,2] if i==0 else [2+i]):
            x,y = (slot % 4)*256,(slot//4)*286
            tile = Image.open(root/p).convert("RGB")
            draw = ImageDraw.Draw(tile)
            if slot==0:
                title = f"#{number(p)}   Original"
            elif slot==1:
                title = f"Ground truth   {len(row['gt'])}"
                for j,b in enumerate(row["gt"]):
                    draw.rectangle(b,outline=["#00ffda","#ffb700","#ef69ff"][j%3],width=2)
            else:
                title = f"{name} {pct}%    FP {row['fp']}   FN {row['fn']}"
                for j,b in enumerate(row["pred"]):
                    draw.rectangle(b,outline="#00ff88" if j in row["correct"] else "#ff3030",width=2)
            sheet.paste(tile.resize((256,256)),(x,y+30))
            ImageDraw.Draw(sheet).text((x+7,y+4),title,font=font,fill="#112232")
for j,p in enumerate(paths):
    sheet = sheets[p].crop((0,0,1024,572))
    sheet.save(out/f"{number(p)}.jpg",quality=95)
preview = Image.new("RGB",(5*256,3*286),"#f4f6fb")
for i,p in enumerate(common[:15]):
    tile = sheets[p].crop((256,0,512,286))
    ImageDraw.Draw(tile).rectangle((0,0,255,29),fill="#f4f6fb")
    ImageDraw.Draw(tile).text((6,4),f"#{number(p)}    FP + FN = {errors[p].total()}",font=font,fill="#112232")
    preview.paste(tile,((i%5)*256,(i//5)*286))
preview.save(out/"overview.jpg",quality=95)
with (out/"counts.csv").open("w",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(["image_id","model","percent","tp","fp","fn","image"])
    writer.writerows(table)

