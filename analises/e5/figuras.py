"""Figuras SVG determinísticas dos diagnósticos E5."""
from html import escape

import numpy as np
from scipy import stats


def text(x,y,s,size=12):
    return f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(s))}</text>'


def line(x,y,x2,y2,color="#9299a0"):
    return f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}"/>'


def box(x,y,w,h,fill,stroke="none"):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}"/>'


def dot(x,y):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.1" fill="#006c8a" opacity=".55"/>'


def save(path,body,w,h):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
                    f'<rect width="100%" height="100%" fill="#fff"/>'
                    f'<g font-family="system-ui,sans-serif" fill="#222">\n'+ "\n".join(body)+"\n</g></svg>\n",
                    encoding="utf-8")


def scale(values,x,w):
    a,b=float(min(values)),float(max(values))
    return lambda v:x+w*(v-a)/(b-a or 1)


def scatter(body, x, y, title, left, top, w=250, h=145, reference=None):
    body.append(text(left,top-10,title,13))
    sx,sy=scale(x,left,w),scale(y,top+h,-h)
    body.extend([line(left,top+h,left+w,top+h),line(left,top,left,top+h),
                 text(left,top+h+15,f"{min(x):.2f}",10),text(left+w-32,top+h+15,f"{max(x):.2f}",10),
                 text(left-34,top+5,f"{max(y):.2f}",10),text(left-34,top+h,f"{min(y):.2f}",10)])
    if reference:
        a,b=reference
        body.append(line(sx(min(x)),sy(a*min(x)+b),sx(max(x)),sy(a*max(x)+b),"#a72d16"))
    body.extend(dot(sx(ix),sy(iy)) for ix,iy in zip(x,y))


def qq(body, values, title, left, top, w=230, h=130):
    if len(values)<3 or np.ptp(values)==0:
        body.append(text(left,top,title+" · indisponível",12))
        return
    (x,y),(slope,intercept,_)=stats.probplot(values,dist="norm")
    scatter(body,x,y,title,left,top,w,h,(slope,intercept))


def render(data,conf,out):
    x,p,y = data["excesso"],data["pop"],data["recorde"]
    regions=conf["regioes"]
    body=[text(24,29,"E5 · Diagnósticos exploratórios no recorte de 2024",20)]
    counts,edges=np.histogram(x,bins=16)
    left,top,w,h=54,84,256,150
    body.extend([text(left,top-12,"H1 · Histograma do excesso Ridge",13),line(left,top+h,left+w,top+h),
                 text(left,top+h+16,f"{edges[0]:.2f} log",10),
                 text(left+w-45,top+h+16,f"{edges[-1]:.2f} log",10),
                 text(9,top+7,max(counts),10)])
    for i,n in enumerate(counts):
        height=h*n/max(counts)
        body.append(box(left+i*w/16,top+h-height,w/16-1,height,"#006c8a"))
    qq(body,x,"H1 · Q–Q global",403,84,w,150)
    scatter(body,np.log(p),x,"H4 · log(população) × excesso Ridge",750,84,w,150)
    body.append(text(54,300,"H5 · Proporção de recordes estritos por região",14))
    for i,r in enumerate(regions):
        part=y[data["regiao"]==r]
        v=part.mean()
        y0=318+31*i
        body.extend([text(54,y0+13,r,12),box(156,y0,500*v,19,"#006c8a"),
                     text(165+500*v,y0+14,f"{100*v:.1f}% ({int(part.sum())}/{len(part)})",12)])
    save(out/"diagnosticos.svg",body,1050,492)

    body=[text(24,27,"H2–H3 · Q–Q de resíduos centrados dentro de cada grupo",19)]
    groups=[(r,x[data["regiao"]==r]) for r in regions]
    groups += [(l,x[data["nivel"]==l]) for l in ("baixa","media","alta")]
    for i,(label,v) in enumerate(groups):
        qq(body,v-v.mean() if len(v) else v,f"{label} · n={len(v)}",52+(i%4)*267,66+(i//4)*184,207,123)
    body.append(text(24,423,"Distribuições dos excessos · mínimo, quartis, mediana e máximo",16))
    sx=scale(x,140,860)
    for i,(label,v) in enumerate(groups):
        if not len(v):
            continue
        x0,x1,x2,x3,x4=map(sx,np.quantile(v,[0,.25,.5,.75,1]))
        yy=449+23*i
        body.extend([text(24,yy+4,label,11),line(x0,yy,x4,yy),box(x1,yy-7,x3-x1,14,"#d8edf0","#006c8a"),
                     line(x2,yy-7,x2,yy+7,"#20262a")])
    body.append(text(140,645,f"Excesso em log · extremos do painel: {min(x):.2f} a {max(x):.2f}",12))
    save(out/"pressupostos.svg",body,1080,665)
    return ["diagnosticos.svg","pressupostos.svg"]
