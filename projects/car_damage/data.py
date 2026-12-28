"""Procedural vehicle-panel images. Every image is synthetic, not a real inspection."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES=("undamaged","scratch","dent","crack")
SIZE=32

def render_panel(label, rng):
    """Render varying panel colour, reflections, edges and four visual defect types."""
    n=96
    xx,yy=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n))
    base=rng.uniform(74,200,3)
    angle=rng.uniform(-.65,.65)
    stripe=np.exp(-((xx*np.cos(angle)+yy*np.sin(angle)-rng.uniform(-.4,.4))/.31)**2)
    arr=base[None,None,:]+stripe[...,None]*rng.uniform(12,43)+yy[...,None]*rng.uniform(-32,28)
    arr+=rng.normal(0,2.4,(n,n,3))
    image=Image.fromarray(np.uint8(np.clip(arr,0,255)))
    draw=ImageDraw.Draw(image)
    # Random body-panel seam and highlights, present in all classes.
    edge=int(rng.integers(5,15)); shade=tuple(np.uint8(np.clip(base-30,0,255)))
    draw.line([(edge,0),(max(1,edge-6),n)],fill=shade,width=int(rng.integers(1,3)))
    if rng.random()<.5: draw.line([(0,n-8),(n,n-14)],fill=shade,width=2)
    cx,cy=rng.integers(30,67,2)
    theta=rng.uniform(-np.pi,np.pi)
    dx,dy=np.cos(theta),np.sin(theta)
    if label==1:  # parallel shallow abrasion, with variable angle
        for offset in rng.integers(-5,6,int(rng.integers(2,5))):
            length=rng.uniform(22,45)
            a=(cx-dx*length/2-dy*offset,cy-dy*length/2+dx*offset)
            b=(cx+dx*length/2-dy*offset,cy+dy*length/2+dx*offset)
            draw.line([a,b],fill=tuple(np.uint8(np.clip(base+rng.choice([-55,68]),0,255))),width=int(rng.integers(2,4)))
    elif label==2: # smooth local depression with shadow and highlight
        a=np.array(image,dtype=float)
        u=(xx-(cx/48-1))*np.cos(theta)+(yy-(cy/48-1))*np.sin(theta)
        v=-(xx-(cx/48-1))*np.sin(theta)+(yy-(cy/48-1))*np.cos(theta)
        radius=rng.uniform(.27,.43)
        dent=np.exp(-((u/radius)**2+(v/(radius*.7))**2))
        effect= -rng.uniform(80,120)*dent+rng.uniform(80,140)*u/radius*dent
        a+=effect[...,None]; image=Image.fromarray(np.uint8(np.clip(a,0,255)))
    elif label==3: # irregular branching fracture
        points=[]
        for t in np.linspace(-23,23,8):
            jitter=rng.uniform(-6,6)
            points.append((cx+t*dx-jitter*dy,cy+t*dy+jitter*dx))
        color=tuple(np.uint8(np.clip(base-95,0,255)))
        draw.line(points,fill=color,width=4)
        for p in points[2:6:2]:
            draw.line([p,(p[0]-dy*19,p[1]+dx*19)],fill=color,width=3)
    if rng.random()<.45: image=image.filter(ImageFilter.GaussianBlur(rng.uniform(.15,.6)))
    if rng.random()<.5: image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.asarray(image.resize((SIZE,SIZE),Image.Resampling.LANCZOS))

def make_split(per_class,seed):
    rng=np.random.default_rng(seed)
    x=np.stack([render_panel(label,rng) for label in range(len(CLASSES)) for _ in range(per_class)])
    y=np.repeat(np.arange(len(CLASSES)),per_class)
    p=rng.permutation(len(y))
    return x[p],y[p]

def preprocess(images):
    return np.asarray(images,dtype=np.float32)/255.0
