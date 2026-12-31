"""Write a standalone comparison from the paired bootstrap report. No dependencies."""
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape

def plot(info,subset):
    body=[]
    def label(x,y,text,size=18,color='#153c33',weight=400,anchor='start'):
        body.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(text)}</text>')
    def line(x,y,xx,yy,col,width=1):
        body.append(f'<line x1="{x:.2f}" x2="{xx:.2f}" y1="{y}" y2="{yy}" stroke="{col}" stroke-width="{width}" stroke-linecap="round"/>')
    dark='#103f35'
    muted='#47655d'
    gold='#994810'
    body.append('<rect width="1100" height="548" rx="14" fill="#f8f8ef"/>')
    label(32,40,'Which leaves matched the correct plant?',30,dark,700)
    label(32,72,'Maize and weeds   /   WeedsGalore test images   /   95% paired bootstrap intervals',18,muted)
    labels=[('pointRate','Correct parent'),('pairRate','Distinct leaves, correct parent'),
            ('shared','Both found a leaf¹'),('overlap','Linked pixel overlap'),('mask','Plant mask F1'),('tinyRecall','Tiny weed mask recall')]
    data=dict(info['metrics'])
    data['shared']=dict(subset,baseline=subset['before'],selected=subset['after'])
    lim=max(10,10*int(1+max(abs(data[k][s])*10 for k,_ in labels for s in ['low','high'])))
    axis=lambda x:760+155*x*100/lim
    for x,head in [(374,'Original'),(495,'Updated'),(1058,'Change')]:
        label(x,114,head,17,muted,600,'end')
    label(760,114,'Change in percentage points',17,muted,600,'middle')
    line(31,130,1066,130,'#bed1c3')
    for k in (-lim,0,lim):
        x=axis(k/100)
        line(x,134,x,434,'#9bafa3' if not k else '#dae1d7',2 if not k else 1)
        label(x,455,'0' if not k else f'{k:+}',16,muted,400,'middle')
    for i,(key,title) in enumerate(labels):
        y=157+i*50
        row=data[key]
        if i==3:line(30,y-25,1066,y-25,'#cbd8d0')
        c=dark if i<3 else muted
        label(32,y+6,title,18,c,700 if i<3 else 400)
        for x,m in [(374,'baseline'),(495,'selected')]:
            label(x,y+6,f"{100*row[m]:.1f}%",19,c,700 if m=='selected' else 400,'end')
        a,b,v=[axis(row[k]) for k in ('low','high','difference')]
        color=gold if row['difference']<0 else '#007461'
        line(a,y,b,y,color,3)
        for x in (a,b):line(x,y-6,x,y+6,color,2)
        body.append(f'<circle cx="{v:.1f}" cy="{y}" r="4.3" fill="{color}" stroke="#f8f8ef" stroke-width="1.5"/>')
        label(1058,y+6,f"{100*row['difference']:+.1f}",19,color,700,'end')
    line(30,470,1066,470,'#cbd8d0')
    label(32,500,'¹ Correct parent at 179 points covered by both models. Rows above use 277 points and 346 pairs on 18 photos.',17,muted)
    label(32,527,'AI-marked points lack expert review. The last three rows use 26 photos. Pixel overlap uses whole-plant masks.',17,muted)
    return '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="548" viewBox="0 0 1100 548" role="img" aria-labelledby="title">\n<title id="title">Paired results for the original and updated browser models</title>\n'+'\n'.join(body)+'\n</svg>\n'

if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    subset=json.loads(Path(sys.argv[2]).read_text(encoding='utf8'))
    Path(sys.argv[3]).write_text(plot(data,subset),encoding='utf8',newline='\n')
