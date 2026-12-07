"""Render every publication page, make contact sheets and record page counts."""
import hashlib
import json
import subprocess
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from draft04_publication import BASE,PUB

def render():
    folder=BASE/'artifacts/draft04/publication/review'
    folder.mkdir(exist_ok=True,parents=True)
    record={}
    for label,pdf in [('paper',PUB/'manuscript.pdf'),('slides',PUB/'slides/tutorial.pdf')]:
        count=int(next(l.split(':')[1] for l in subprocess.check_output(['pdfinfo',pdf],text=True).splitlines() if l.startswith('Pages:')))
        subprocess.run(['pdftoppm','-r','112','-png',pdf,folder/label],check=True)
        images=[]
        for i in range(1,count+1):
            path=folder/f'{label}-{i:0{len(str(count))}d}.png'
            im=Image.open(path).convert('RGB')
            im.thumbnail((390,495) if label=='paper' else (520,295))
            images.append(im)
        cols=2 if label=='slides' else 3
        w=max(x.width for x in images)+12;h=max(x.height for x in images)+28
        sheet=Image.new('RGB',(w*cols,h*((len(images)+cols-1)//cols)),'#c9d4d8')
        draw=ImageDraw.Draw(sheet)
        for i,img in enumerate(images):
            xx=(i%cols)*w+6;yy=(i//cols)*h+5
            sheet.paste(img,(xx,yy));draw.text((xx,yy+img.height+2),f'{label} {i+1}',fill='#142836')
        sheet.save(folder/f'{label}-overview.jpg',quality=88)
        record[label]=dict(pages=count,sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
    (PUB/'evidence/rendered_pages.json').write_text(json.dumps(record,indent=2)+'\n')
if __name__=='__main__':render()
