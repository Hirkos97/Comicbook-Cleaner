import sys, numpy as np, cv2
sys.path.insert(0,"/home/claude")
import comic_cleaner as cc
rng=np.random.default_rng(1)
paper=np.array([0.97,0.96,0.94],np.float32)
def page(h=900,w=640):
    im=np.ones((h,w,3),np.float32)*paper
    im+=rng.normal(0,0.004,im.shape).astype(np.float32)
    return im
ok=True
def chk(name,cond):
    global ok; print(("ok   " if cond else "FAIL ")+name); ok&=bool(cond)

# 1. ragged dark rim 22 px on the left, blank paper behind, art frame far inside
im=page(); depth=(20+3*np.sin(np.arange(900)/17.0)).astype(int)
for y in range(900): im[y,:depth[y]]=[0.25,0.2,0.18]
cv2.rectangle(im,(150,200),(520,700),(0.05,0.05,0.05),3)
before=im.copy(); out,share,cuts=cc.rebuild_sides(im)
chk("rim found on the left only: %s"%cuts, set(cuts)=={"left"} and 20<=cuts["left"]<=40)
chk("rim replaced by paper (max diff %.3f)"%np.abs(out[:,:18]-paper).max(), np.abs(out[:,:18]-paper).max()<0.03)
chk("input not modified", np.array_equal(im,before))
chk("everything deeper than the cut untouched", np.array_equal(out[:,cuts["left"]+4:],before[:,cuts["left"]+4:]))
chk("dtype / finite", out.dtype==np.float32 and np.isfinite(out).all() and out.shape==im.shape)
o2,_,c2=cc.rebuild_sides(im,cuts_in=cuts); chk("cuts_in gives the same picture", np.abs(o2-out).max()<1e-6 and c2==cuts)
# 2. full-bleed art to the edge: nothing
im=page(); im[:,:]=[0.9,0.8,0.2]; cv2.rectangle(im,(0,100),(300,500),(0.8,0.1,0.1),-1)
o,_,c=cc.rebuild_sides(im); chk("full-bleed colour art untouched %s"%c, c=={} and np.array_equal(o,im))
# 3. art frame 25 px from the edge with blank paper outside: not touched
im=page(); cv2.rectangle(im,(25,60),(600,840),(0.05,0.05,0.05),4)
o,_,c=cc.rebuild_sides(im); chk("frame close to the edge untouched %s"%c, np.array_equal(o,im))
# 4. odd inputs
for nm,a in (("tiny",np.ones((50,40,3),np.float32)*.9),("blank",np.ones((600,400,3),np.float32)),("black",np.zeros((600,400,3),np.float32)),
             ("noise",rng.random((600,400,3)).astype(np.float32)),("grey ramp",np.tile(np.linspace(0,1,400,dtype=np.float32)[None,:,None],(600,1,3))),
             ("wide",page(220,3000)),("tall",page(3000,220))):
    try:
        o,s,c=cc.rebuild_sides(a); chk("%s: no crash, shape kept, finite (%s)"%(nm,c), o.shape==a.shape and np.isfinite(o).all() and o.dtype==a.dtype)
    except Exception as e:
        chk("%s raised %r"%(nm,e), False)
# 5. rim only a thin sliver (6 px of light scanner bed) on the right
im=page(); im[:, -6:]=[0.8,0.85,0.95]
o,_,c=cc.rebuild_sides(im); chk("scanner-bed sliver on the right rebuilt %s"%c, "right" in c and np.abs(o[:,-6:]-paper).max()<0.03)
# 6. bad edge only on 5% of the side -> left alone
im=page(); im[100:145,:12]=[0.2,0.2,0.2]
o,_,c=cc.rebuild_sides(im); chk("a small local damage (5%% of the side) is left alone %s"%c, c=={})
# 7. grey (float64) input
im=page().astype(np.float64)
for y in range(900): im[y,:20]=[0.25,0.2,0.18]
o,_,c=cc.rebuild_sides(im); chk("float64 input keeps its dtype %s"%o.dtype, o.dtype==np.float64 and "left" in c)
print("ALL OK" if ok else "SOME FAILED")
