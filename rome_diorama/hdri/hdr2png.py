import bpy, sys, numpy as np
args = sys.argv[sys.argv.index('--')+1:]
for fn in args:
    im = bpy.data.images.load(fn)
    w, h = im.size
    px = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
    # downsample 2x
    px = px[:h//2*2, :w//2*2].reshape(h//2, 2, w//2, 2, 3).mean(axis=(1, 3))
    lum = 0.2126*px[...,0]+0.7152*px[...,1]+0.0722*px[...,2]
    k = 0.18/np.exp(np.mean(np.log(lum+1e-4)))
    x = px*k; x = x/(1+x)*1.6; x = np.clip(x,0,1)**(1/2.2)
    np.save(fn.replace('.hdr','_prev.npy'), (x*255).astype(np.uint8))
    print(fn, w, h, 'mean lum', float(lum.mean()), 'max', float(lum.max()))
