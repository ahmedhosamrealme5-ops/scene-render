#!/usr/bin/env python3
"""Render one animated scene of the channel's 2D pipeline.

Usage:
  python render.py --scene hall --frames 1 --out out/one
  python render.py --scene hall --frames 72 --fps 24 --out out/seq --encode out/seq.mp4

Every frame is drawn from scratch at 2x supersampling (2160x3840) and
downsampled to 1080x1920, exactly like the still covers. Nothing is cached
between frames, so the timing this prints is the real cost of a frame.

Writes times.json next to --out with per-frame wall times.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import numpy as np
from PIL import ImageFont
from PIL import Image, ImageDraw, ImageFilter
import math, random

SS=int(os.environ.get('SS','2'))
W,H=1080,1920
S=SS
CW,CH=W*S,H*S
NAVY=(10,20,33); GOLD=(232,180,74); CREAM=(240,234,216); INK=(12,18,26); WHITE=(246,246,244)

def toimg(a): return Image.fromarray(np.clip(a*255,0,255).astype(np.uint8)).convert('RGBA')
def nparr(i): return np.asarray(i.convert('RGB')).astype(np.float32)/255.0

def vgrad(top,bot,h=CH,w=CW):
    t=np.array(top,np.float32)/255; b=np.array(bot,np.float32)/255
    r=np.linspace(0,1,h,dtype=np.float32)[:,None,None]
    return toimg(t[None,None,:]*(1-r)+b[None,None,:]*r)

def noise(w,h,scale,seed,oct=4):
    from scipy.ndimage import gaussian_filter, zoom
    rng=np.random.default_rng(seed); out=np.zeros((h,w),np.float32); amp=1.; tot=0.
    for o in range(oct):
        gw=max(2,int(w/scale/(2**o))); gh=max(2,int(h/scale/(2**o)))
        g=gaussian_filter(rng.random((gh,gw)).astype(np.float32),1.0)
        out+=zoom(g,(h/gh,w/gw),order=1)[:h,:w]*amp; tot+=amp; amp*=0.5
    out/=tot; return (out-out.min())/(out.max()-out.min()+1e-6)

def radial(cx,cy,r,w=CW,h=CH):
    yy,xx=np.mgrid[0:h,0:w]
    return np.clip(1-np.sqrt((xx-cx)**2+(yy-cy)**2)/r,0,1).astype(np.float32)

def glow(img,cx,cy,r,color,strength,ellipse=1.0):
    a=nparr(img); g=radial(cx*S,cy*S,r*S)**2
    if ellipse!=1.0:
        yy,xx=np.mgrid[0:CH,0:CW]
        g=g*np.clip(1-np.abs(yy-cy*S)/(r*S*ellipse),0,1)
    c=np.array(color,np.float32)/255
    return toimg(np.clip(a+g[:,:,None]*c[None,None,:]*strength,0,1))

def vignette(img,s=0.5):
    a=nparr(img); g=radial(CW*0.5,CH*0.52,max(CW,CH)*0.8)
    return toimg(np.clip(a*(1-s*(1-g))[:,:,None],0,1))

def grain(img,amt=0.035,seed=5):
    a=nparr(img); rng=np.random.default_rng(seed)
    return toimg(np.clip(a*(1+rng.normal(0,1,(CH,CW,1)).astype(np.float32)*amt),0,1))

# ---------- shared scenery helpers ----------
def sky(img, stars=True, moon=None, cloud_seed=4):
    if stars:
        rng=np.random.default_rng(cloud_seed); d=ImageDraw.Draw(img)
        for i in range(180):
            x=rng.uniform(0,W); y=rng.uniform(0,860); r=rng.uniform(0.5,1.6)
            d.ellipse([(x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S], fill=(226,238,252,int(rng.uniform(25,115))))
    if moon:
        img=glow(img, moon[0], moon[1], moon[2], moon[3], moon[4])
    for (yy,al,sc) in [(180,24,300),(330,18,220)]:
        cl=Image.new('RGBA',(CW,CH),(0,0,0,0)); cd=ImageDraw.Draw(cl)
        rng=np.random.default_rng(cloud_seed+7)
        for i in range(6):
            cd.ellipse([rng.uniform(-250,350)*S,(yy+rng.uniform(-50,50))*S,rng.uniform(600,1350)*S,(yy+150)*S], fill=(64,90,118,al))
        img.alpha_composite(cl.filter(ImageFilter.GaussianBlur(34*S)))
    return img

def bergs(img, hor, deep=True):
    def berg(pts,col,alpha,blur):
        l=Image.new('RGBA',(CW,CH),(0,0,0,0)); dd=ImageDraw.Draw(l)
        dd.polygon([(x*S,y*S) for x,y in pts], fill=col+(alpha,))
        img.alpha_composite(l.filter(ImageFilter.GaussianBlur(blur*S)) if blur else l)
    berg([(0,hor),(110,hor-250),(280,hor-130),(430,hor)],(126,158,182),205,5)
    berg([(540,hor),(690,hor-290),(880,hor-160),(1020,hor)],(118,150,176),210,5)
    for (bx,by,bh,bw) in [(190,hor+8,300,340),(900,hor+12,350,390)]:
        pts=[(bx-bw/2,by),(bx-bw*0.42,by-bh*0.45),(bx-bw*0.12,by-bh*0.85),(bx+bw*0.12,by-bh),
             (bx+bw*0.42,by-bh*0.55),(bx+bw*0.5,by)]
        l=Image.new('RGBA',(CW,CH),(0,0,0,0)); dd=ImageDraw.Draw(l)
        dd.polygon([(x*S,y*S) for x,y in pts], fill=(162,196,214,255))
        dd.polygon([(x*S,y*S) for x,y in [(bx+bw*0.12,by-bh),(bx+bw*0.42,by-bh*0.55),(bx+bw*0.2,by-bh*0.3),(bx*1.0,by-bh*0.6)]], fill=(202,224,238,255))
        dd.polygon([(x*S,y*S) for x,y in [(bx-bw*0.42,by-bh*0.45),(bx-bw*0.12,by-bh*0.85),(bx-bw*0.02,by-bh*0.42)]], fill=(116,154,178,255))
        img.alpha_composite(l.filter(ImageFilter.GaussianBlur(0.9*S)))
    hz=Image.new('RGBA',(CW,CH),(0,0,0,0)); hd=ImageDraw.Draw(hz)
    hd.rectangle([0,(hor-130)*S,CW,(hor+30)*S], fill=(150,182,204,42))
    img.alpha_composite(hz.filter(ImageFilter.GaussianBlur(30*S)))
    return img

def ground(img, hor, top=(180,198,216), bot=(60,84,112), seed=11):
    g=vgrad(top,bot,h=CH-hor*S)
    gl=Image.new('RGBA',(CW,CH),(0,0,0,0)); gl.paste(g.convert('RGBA'),(0,hor*S)); img.alpha_composite(gl)
    n=noise(CW,CH-hor*S,150,seed,5)
    sh=Image.fromarray((np.stack([n*46]*3,-1)).astype(np.uint8)).convert('RGBA'); sh.putalpha(70)
    img.alpha_composite(sh,(0,hor*S))
    n2=noise(CW,CH-hor*S,45,seed+2,3)
    f2=Image.fromarray((np.stack([n2*24]*3,-1)).astype(np.uint8)).convert('RGBA'); f2.putalpha(44)
    img.alpha_composite(f2,(0,hor*S))
    return img

def snowfall(img, seed=9):
    rng=np.random.default_rng(seed)
    for cnt,blur,rmin,rmax,alpha in [(120,3.4,5,9,100),(260,1.4,2,4,125),(460,0.3,0.8,2.0,140)]:
        sl=Image.new('RGBA',(CW,CH),(0,0,0,0)); sd=ImageDraw.Draw(sl)
        for i in range(cnt):
            sx=rng.uniform(0,W); sy=rng.uniform(0,H); r=rng.uniform(rmin,rmax)
            sd.ellipse([(sx-r)*S,(sy-r)*S,(sx+r)*S,(sy+r)*S], fill=(240,246,252,int(alpha*rng.uniform(0.55,1.0))))
        img.alpha_composite(sl.filter(ImageFilter.GaussianBlur(blur*S*0.6)))
    return img

def finish(img, vig=0.45):
    a=nparr(img); lum=a.mean(axis=2,keepdims=True)
    a=a*0.92+a*lum*0.08; a[:,:,0]*=1.03
    img=toimg(np.clip(a,0,1))
    tex=Image.fromarray((noise(CW,CH,3,31,3)*255).astype(np.uint8))
    ta=nparr(img); t=(np.asarray(tex).astype(np.float32)/255.0-0.5)
    img=toimg(np.clip(ta+t[:,:,None]*0.05,0,1))
    img=vignette(img,vig); img=grain(img,0.035,5)
    return img



def snow_layer(t, seed, count, speed, rmin, rmax, alpha, blur):
    """One depth layer of snow, advanced by t seconds and wrapped vertically."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, W, count)
    ys = rng.uniform(0, H, count)
    rs = rng.uniform(rmin, rmax, count)
    sp = rng.uniform(0.6, 1.4, count) * speed
    al = rng.uniform(0.55, 1.0, count) * alpha
    sl = Image.new('RGBA', (CW, CH), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sl)
    for x, y, r, v, a in zip(xs, ys, rs, sp, al):
        yy = (y + t * v) % (H + 40) - 20
        sd.ellipse([(x - r) * S, (yy - r) * S, (x + r) * S, (yy + r) * S],
                   fill=(240, 246, 252, int(a)))
    return sl.filter(ImageFilter.GaussianBlur(blur * S * 0.6))


def scene_hall(t):
    HOR = 1230
    img = vgrad((6, 12, 22), (26, 46, 66))
    img = sky(img, moon=(230, 240, 520, (96, 150, 196), 0.42))
    img = bergs(img, HOR)
    img = ground(img, HOR)
    x0, x1, base, wall, peak = 130, 850, 1500, 300, 190
    cx = (x0 + x1) // 2
    d = ImageDraw.Draw(img)
    d.polygon([((x0 - 46) * S, (base - wall) * S), (cx * S, (base - wall - peak) * S),
               ((x1 + 46) * S, (base - wall) * S)], fill=(40, 54, 40, 255))
    d.rectangle([x0 * S, (base - wall) * S, x1 * S, base * S], fill=(112, 108, 98, 255))
    rng = np.random.default_rng(21)
    st = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); sd = ImageDraw.Draw(st)
    y = base - wall
    while y < base:
        hgt = rng.uniform(16, 26); x = x0 - rng.uniform(0, 30)
        while x < x1:
            wd = rng.uniform(32, 68); tt = rng.uniform(-20, 14)
            c = tuple(int(np.clip(v + tt, 0, 255)) for v in (112, 108, 98))
            sd.rectangle([x * S, y * S, min(x + wd, x1) * S, min(y + hgt, base) * S],
                         fill=c + (255,), outline=(84, 82, 76, 150), width=int(1.4 * S))
            x += wd + 2
        y += hgt + 2
    img.alpha_composite(st.filter(ImageFilter.GaussianBlur(0.4 * S)))
    rt = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); rd = ImageDraw.Draw(rt)
    for i in range(1300):
        rx = rng.uniform(x0 - 46, x1 + 46); ry = rng.uniform(base - wall - peak, base - wall)
        if abs(rx - cx) / ((x1 - x0) / 2 + 46) <= (1 - (base - wall - ry) / peak):
            r = rng.uniform(2, 5)
            rd.ellipse([(rx - r) * S, (ry - r) * S, (rx + r) * S, (ry + r) * S],
                       fill=(66, 88, 58, int(rng.uniform(50, 150))))
    img.alpha_composite(rt.filter(ImageFilter.GaussianBlur(0.6 * S)))
    cap = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); cd = ImageDraw.Draw(cap)
    cd.polygon([((x0 - 50) * S, (base - wall + 6) * S), (cx * S, (base - wall - peak - 8) * S),
                ((x1 + 50) * S, (base - wall + 6) * S), ((x1 + 34) * S, (base - wall + 38) * S),
                (cx * S, (base - wall - peak + 28) * S), ((x0 - 34) * S, (base - wall + 38) * S)],
               fill=(230, 240, 248, 255))
    img.alpha_composite(cap.filter(ImageFilter.GaussianBlur(2.2 * S)))
    ao = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); ad = ImageDraw.Draw(ao)
    ad.rectangle([x0 * S, (base - 30) * S, x1 * S, (base + 30) * S], fill=(30, 48, 72, 115))
    img.alpha_composite(ao.filter(ImageFilter.GaussianBlur(13 * S)))
    d = ImageDraw.Draw(img)
    d.rectangle([(cx - 58) * S, (base - 176) * S, (cx + 58) * S, base * S], fill=(62, 44, 30, 255))
    for i in range(4):
        d.line([(cx - 56 + i * 28) * S, (base - 176) * S, (cx - 56 + i * 28) * S, base * S],
               fill=(42, 28, 18, 255), width=int(2 * S))
    d.rectangle([(cx - 66) * S, (base - 186) * S, (cx + 66) * S, (base - 172) * S], fill=(84, 60, 40, 255))
    wx0, wy0, wx1, wy1 = x0 + 70, base - 216, x0 + 160, base - 142
    # candle in the window breathes: the only motion in the frame that is not weather
    flick = 1.0 + 0.055 * np.sin(2 * np.pi * 2.7 * t) + 0.035 * np.sin(2 * np.pi * 6.1 * t + 1.3)
    wcol = tuple(int(np.clip(v * flick, 0, 255)) for v in (255, 206, 130))
    d.rectangle([wx0 * S, wy0 * S, wx1 * S, wy1 * S], fill=wcol + (255,))
    d.line([((wx0 + wx1) / 2) * S, wy0 * S, ((wx0 + wx1) / 2) * S, wy1 * S],
           fill=(70, 48, 28, 255), width=int(4 * S))
    d.rectangle([wx0 * S, wy0 * S, wx1 * S, wy1 * S], outline=(70, 48, 28, 255), width=int(4 * S))
    img = glow(img, (wx0 + wx1) / 2, (wy0 + wy1) / 2, 300, (255, 176, 92), 0.85 * flick)
    img = glow(img, (wx0 + wx1) / 2, base + 60, 430, (255, 168, 88), 0.42 * flick, ellipse=2.1)
    sh = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); shd = ImageDraw.Draw(sh)
    shd.polygon([((wx0 + 10) * S, (wy0 + 16) * S), ((wx1 - 10) * S, (wy0 + 10) * S),
                 ((wx1 + 180) * S, (base + 330) * S), ((wx0 - 50) * S, (base + 340) * S)],
                fill=(255, 190, 120, 36))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(26 * S)))
    cs = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); csd = ImageDraw.Draw(cs)
    csd.polygon([(x0 * S, base * S), (x1 * S, base * S), ((x1 + 250) * S, (base + 140) * S),
                 ((x0 + 130) * S, (base + 160) * S)], fill=(30, 48, 72, 115))
    img.alpha_composite(cs.filter(ImageFilter.GaussianBlur(17 * S)))
    fx, fb, fh = 960, 1520, 370
    d = ImageDraw.Draw(img)
    fs = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); fsd = ImageDraw.Draw(fs)
    fsd.polygon([((fx - 40) * S, fb * S), ((fx + 40) * S, fb * S), ((fx + 240) * S, (fb + 80) * S),
                 ((fx + 150) * S, (fb + 90) * S)], fill=(30, 48, 72, 110))
    img.alpha_composite(fs.filter(ImageFilter.GaussianBlur(12 * S)))
    d = ImageDraw.Draw(img)
    d.polygon([((fx - 56) * S, fb * S), ((fx - 42) * S, (fb - fh * 0.70) * S),
               ((fx - 16) * S, (fb - fh * 0.82) * S), ((fx + 16) * S, (fb - fh * 0.82) * S),
               ((fx + 42) * S, (fb - fh * 0.70) * S), ((fx + 56) * S, fb * S)], fill=(28, 38, 56, 255))
    d.ellipse([(fx - 30) * S, (fb - fh * 0.95) * S, (fx + 30) * S, (fb - fh * 0.70) * S], fill=(28, 38, 56, 255))
    d.ellipse([(fx - 15) * S, (fb - fh * 0.89) * S, (fx + 15) * S, (fb - fh * 0.75) * S], fill=(158, 124, 100, 255))
    d.polygon([((fx - 52) * S, (fb - fh * 0.66) * S), ((fx + 52) * S, (fb - fh * 0.66) * S),
               ((fx + 64) * S, (fb - fh * 0.50) * S), ((fx - 64) * S, (fb - fh * 0.50) * S)], fill=(28, 38, 56, 255))
    d.line([((fx - 60) * S), ((fb - fh * 0.94) * S), ((fx - 66) * S), (fb * S)], fill=(70, 52, 36, 255), width=int(7 * S))
    d.line([((fx + 42) * S), ((fb - fh * 0.58) * S), ((fx + 60) * S), ((fb - fh * 0.42) * S)], fill=(28, 38, 56, 255), width=int(16 * S))
    d.rectangle([(fx + 52) * S, (fb - fh * 0.42) * S, (fx + 84) * S, (fb - fh * 0.28) * S], fill=(255, 200, 120, 255))
    img = glow(img, fx + 68, fb - fh * 0.35, 165, (255, 190, 110), 0.9 * flick)
    rim = Image.new('RGBA', (CW, CH), (0, 0, 0, 0)); rd = ImageDraw.Draw(rim)
    rd.line([((fx - 54) * S), ((fb - fh * 0.06) * S), ((fx - 42) * S), ((fb - fh * 0.70) * S)],
            fill=(255, 198, 132, 150), width=int(5 * S))
    rd.arc([(fx - 30) * S, (fb - fh * 0.95) * S, (fx + 30) * S, (fb - fh * 0.70) * S],
           120, 240, fill=(255, 198, 132, 150), width=int(4 * S))
    img.alpha_composite(rim.filter(ImageFilter.GaussianBlur(1.2 * S)))
    img.alpha_composite(snow_layer(t, 11, 120, 26, 5, 9, 100, 3.4))
    img.alpha_composite(snow_layer(t, 12, 260, 46, 2, 4, 125, 1.4))
    img.alpha_composite(snow_layer(t, 13, 460, 78, 0.8, 2.0, 140, 0.3))
    img = finish(img, 0.5)
    return img.convert('RGB')


SCENES = {'hall': scene_hall}


def _render_one(args):
    i, fps, outdir = args
    t0 = time.time()
    im = SCENES['hall'](i / fps).resize((W, H), Image.LANCZOS)
    im.save(os.path.join(outdir, 'frame_%04d.png' % i))
    return i, time.time() - t0



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='hall')
    ap.add_argument('--frames', type=int, default=1)
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--out', default='out')
    ap.add_argument('--encode', default=None)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    fn = SCENES[a.scene]
    os.makedirs(a.out, exist_ok=True)
    times = []
    t_start = time.time()
    if a.workers > 1:
        import multiprocessing as mp
        jobs = [(i, a.fps, a.out) for i in range(a.frames)]
        with mp.Pool(a.workers) as pool:
            for i, dt in pool.imap_unordered(_render_one, jobs):
                times.append(dt)
                print('frame %d  %.2fs' % (i, dt), flush=True)
        times.sort(reverse=True)
    else:
        for i in range(a.frames):
            _, dt = _render_one((i, a.fps, a.out))
            times.append(dt)
            print('frame %d  %.2fs' % (i, dt), flush=True)
    wall = round(time.time() - t_start, 2)
    summary = {'scene': a.scene, 'frames': a.frames, 'fps': a.fps,
               'workers': a.workers,
               'wall_sec': wall,
               'per_frame_sec': times,
               'total_render_sec': round(sum(times), 2),
               'mean_sec': round(sum(times) / len(times), 3)}
    enc = 0.0
    if a.encode:
        t0 = time.time()
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps),
                        '-i', os.path.join(a.out, 'frame_%04d.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', a.encode], check=True)
        enc = round(time.time() - t0, 2)
        summary['encode_sec'] = enc
        summary['file_mb'] = round(os.path.getsize(a.encode) / 1e6, 2)
    summary['end_to_end_sec'] = round(wall + enc, 2)
    with open(os.path.join(a.out, 'times.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
