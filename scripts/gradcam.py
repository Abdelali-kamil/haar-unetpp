"""Grad-CAM for the single network (Selvaraju et al. 2017; segmentation variant, Vinogradova et al. 2020).

For each case: one 128^3 window centred on the predicted whole tumour (from the saved full-volume probabilities), no TTA or
post-processing; sanity check: window WT prediction vs saved WT prediction, Dice >= 0.95. Target per region = sum of its
logits over voxels with probability > 0.5. Layer: decoder node x^{2,2} (conv2_2), with fallback to x^{1,3} (conv1_3) for
all maps if any map is all zero (this happened for ET of sub-JS04, so the paper uses conv1_3). Maps are rectified,
upsampled trilinearly and divided by their maximum. Runs on the CPU; model weights are checked to be unchanged.
Usage: python scripts/gradcam.py   (then python scripts/figures/fig5_gradcam.py)"""
import os,sys,pathlib,json,hashlib
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from brats_gbm.paths import DS007045_DIR  # noqa: E402
OUT=Path(os.environ.get('GRADCAM_OUT',ROOT/'outputs'/'gradcam'))
P=Path(os.environ.get('SINGLE_NET_PROBS',ROOT/'outputs'/'single_network'/'ds007045'/'probs'))   # saved full-volume probabilities (crop centre)
ckpt=Path(os.environ.get('SINGLE_NET_CKPT',ROOT/'checkpoints'/'single_network.pth'))
# representative cases near the 25th/50th/75th percentiles of the single network's Dice (rule: scripts/reproduce_results.py)
cases=[[.25,'sub-BO104'],[.50,'sub-JS04'],[.75,'sub-FO08']]
data=pd.read_csv(DS007045_DIR/'cases.csv').set_index('case')
scores=pd.read_csv(ROOT/'results'/'per_case'/'ds007045'/'haar_unetpp_single.csv',float_precision='round_trip').set_index('Patient_ID')
logpath=OUT/'gradcam_log.json'
maps=OUT/'gradcam_maps'
regions=['ET','TC','WT']
def digest():
    return hashlib.md5(ckpt.read_bytes()).hexdigest()
def save(log):
    logpath.write_text(json.dumps(log,indent=2)+'\n')
def compute():
    import torch
    from scipy.ndimage import center_of_mass
    torch.set_num_threads(4)
    from brats_gbm.data.image import irm_min_max_preprocess,zscore_normalise
    from brats_gbm.model import WaveletUNetPlusPlus
    DEVICE=torch.device('cpu')
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    _sd = ck.get("model_state", ck) if isinstance(ck, dict) else ck
    _ds = any(k.startswith("ds_heads.") for k in _sd)
    _cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    _down = _cfg.get("downsample") if isinstance(_cfg, dict) else None
    if not _down:
        _w = _sd["conv1_0.conv.0.weight"].shape[1] // _sd["conv0_0.conv.0.weight"].shape[0]; _down = {8: "dwt3d"}[_w]
    _bf = (_cfg.get("base_filters") if isinstance(_cfg, dict) else None) or int(_sd["conv0_0.conv.0.weight"].shape[0])
    _norm = (_cfg.get("norm") if isinstance(_cfg, dict) else None) or ("batch" if any(k.endswith("running_mean") for k in _sd) else "instance")
    _inorm = (_cfg.get("normalisation") if isinstance(_cfg, dict) else None) or "minmax"
    NORMALISER = zscore_normalise if _inorm == "zscore" else irm_min_max_preprocess
    model = WaveletUNetPlusPlus(in_channels=4, n_classes=3, downsample=_down, deep_supervision=_ds, base_filters=_bf, norm=_norm).to(DEVICE)
    sd = next((ck[k] for k in ("model_state", "model_state_dict", "state_dict") if k in ck), ck) if isinstance(ck, dict) else ck
    model.load_state_dict(sd, strict=True); model.eval()
    assert NORMALISER is irm_min_max_preprocess
    assert all(p.dtype==torch.float32 for p in model.parameters())
    OUT.mkdir(parents=True,exist_ok=True); maps.mkdir(exist_ok=True)
    log=dict(checkpoint=str(ckpt),md5=digest(),device='cpu',dtype='float32',layer='conv2_2',cases={})
    save(log)
    inputs={}
    for q,key in cases:
        r=data.loc[key]
        img=np.stack([irm_min_max_preprocess(nib.load(p).get_fdata().astype(np.float32)) for p in (r.t1n,r.t1c,r.t2w,r.t2f)])
        wt=np.load(P/(key+'.npz'))['prob'][2]>.5
        assert wt.shape==img.shape[1:]==(182,218,182)
        centre=np.array(center_of_mass(wt))
        start=np.clip(np.rint(centre).astype(int)-64,0,np.array(wt.shape)-128)
        box=tuple(slice(i,i+128) for i in start)
        x=torch.from_numpy(np.ascontiguousarray(img.transpose(0,3,2,1)[(slice(None),)+box[::-1]])).float().unsqueeze(0)
        assert x.shape==(1,4,128,128,128) and x.dtype==torch.float32
        with torch.no_grad():
            logits=model(x)
            assert logits.shape==(1,3,128,128,128)
            w=(logits[0,2].sigmoid()>.5).numpy().transpose(2,1,0)
        ref=wt[box]
        d=float(2*(w&ref).sum()/(w.sum()+ref.sum()))
        g=np.asarray(nib.load(r.seg).dataobj).astype(np.int16)
        z=int(np.isin(g,[1,2,3]).sum((0,1)).argmax())
        log['cases'][key]=dict(centroid_xyz=centre.tolist(),crop_xyz_half_open=[start.tolist(),(start+128).tolist()],slice=z,sanity_dice=d)
        save(log)
        print(key,'WT sanity',d,flush=True)
        if not d>=.95:raise RuntimeError('WT sanity failed, stopping')
        inputs[key]=(x,box,wt.shape)
    def one(x,c):
        with torch.enable_grad():
            logits=model(x)
            mask=(torch.sigmoid(logits[0,c])>.5).detach()
            if not mask.any():return None,'no predicted region'
            score=(logits[0,c]*mask).sum()
            model.zero_grad()
            score.backward()
            a=stored.pop()
            alpha=a.grad.mean(dim=(2,3,4),keepdim=True)
            cam=torch.relu((a.detach()*alpha).sum(1,keepdim=True))
            cam=torch.nn.functional.interpolate(cam,size=(128,)*3,mode='trilinear',align_corners=False)[0,0]
            peak=float(cam.max())
            assert np.isfinite(peak)
            if peak>0:cam/=peak
            return cam.numpy().transpose(2,1,0),peak
    for layer in ['conv2_2','conv1_3']:
        stored=[]
        def hook(module,args,out):
            if layer=='conv2_2':assert out.shape==(1,96,32,32,32)
            out.retain_grad()
            stored[:]=[out]
        handle=getattr(model,layer).register_forward_hook(hook)
        log['layer']=layer
        volumes={}
        fallback=False
        for key,(x,box,shape) in inputs.items():
            volumes[key]={}
            meta=log['cases'][key]
            meta['max_before_scaling']={}
            meta['max_after_scaling']={}
            for c,name in enumerate(regions):
                a,peak=one(x,c)
                print(key,layer,name,peak,flush=True)
                meta['max_before_scaling'][name]=peak
                full=np.zeros(shape,dtype=np.float32)
                if a is not None:full[box]=a
                volumes[key][name]=full
                meta['max_after_scaling'][name]=float(full.max())
                save(log)
                if peak==0:
                    log.setdefault('zero_maps',[]).append([key,layer,name])
                    save(log)
                    if layer=='conv1_3':raise RuntimeError('fallback all zero')
                    fallback=True
                    break
            if fallback:break
        handle.remove()
        if not fallback:break
    assert digest()==log['md5'] and all(torch.equal(v,sd[k]) for k,v in model.state_dict().items())
    for key,vol in volumes.items():
        np.savez_compressed(maps/(key+'.npz'),**vol)
    log['weights_unchanged']=True
    log['completed']=True
    save(log)
if __name__=='__main__' and '--draw' not in sys.argv:compute()
def regions_brats(a): return [a == 4, (a == 1) | (a == 4), a > 0]                     # BraTS 2021 labels 1 NCR, 2 ED, 4 ET
def regions_ds007045_gt(a): et = a == 3; tc = et | (a == 1); return [et, tc, tc | (a == 2)]   # ds007045 staged seg: 1 NCR, 2 ED, 3 ET
def regions_conv(a, conv):
    if conv == "brats21": return regions_brats(a)
    if conv == "nnunet_regions": return [a == 3, (a == 2) | (a == 3), a >= 1]          # common_ext.pred_regions
    raise ValueError(conv)
def dice(p, g):
    s = p.sum() + g.sum(); return 1.0 if s == 0 else 2.0 * (p & g).sum() / s
def to_labels(et, tc, wt):
    out = np.zeros(wt.shape, np.uint8); out[wt] = 2; out[tc] = 1; out[et] = 4; return out
def check(name, reg, gtreg, row):
    for r, p, g in zip(("ET", "TC", "WT"), reg, gtreg):
        d = dice(p, g); assert abs(d - row[f"Dice_{r}"]) < 1e-8, (name, r, d, row[f"Dice_{r}"])
def s67_regions(x, probs):
    from scipy.ndimage import label
    p=np.load(pathlib.Path(probs)/(x+'.npz'))['prob']>.5
    p[1]&=p[2];p[0]&=p[1]
    for a,minimum in zip(p,[5,20,50]):
        lab,n=label(a)
        if n:
            sizes=np.bincount(lab.ravel());sizes[0]=0
            keep=sizes>=minimum
            if not keep.any():keep[sizes.argmax()]=True
            a[:]=keep[lab]
    p[1]&=p[2];p[0]&=p[1]
    if p[0].sum()<100:p[0]=False
    return p
COL = {1: (0.835, 0.369, 0.0), 2: (0.337, 0.706, 0.914), 4: (0.941, 0.894, 0.259)}           # Okabe-Ito: NCR vermillion, ED sky blue, ET yellow

def draw():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42})
    log=json.loads(logpath.read_text())
    assert log['completed'] and log['weights_unchanged'] and digest()==log['md5']
    assert all(log['cases'][k]['sanity_dice']>=.95 for q,k in cases)
    W=122
    H=84
    fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=300)
    titles=['T1ce','Reference','Ours','Grad-CAM ET','Grad-CAM TC','Grad-CAM WT']
    size=18.6
    for i,(q,key) in enumerate(cases):
        r=data.loc[key]
        meta=log['cases'][key]
        greg=regions_ds007045_gt(np.asarray(nib.load(r.seg).dataobj).astype(np.int16))
        kreg=s67_regions(key,P)
        check(key,kreg,greg,scores.loc[key])
        mean=float(np.mean([dice(a,b) for a,b in zip(kreg,greg)]))
        assert abs(mean-scores.loc[key,'Dice_Mean'])<1e-12
        assert f'{mean:.3f}'==('0.914','0.951','0.967')[i]
        meta['mean_dice']=mean
        img3=np.asarray(nib.load(r.t1c).dataobj,np.float32)
        z = int(greg[2].sum((0, 1)).argmax()); img = img3[:, :, z]; img = np.clip(img / np.percentile(img[img > 0], 99.5), 0, 1)
        xs, ys = np.where(greg[2][:, :, z]); cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        h = max(xs.max() - xs.min(), ys.max() - ys.min(), 48) // 2 + 8
        x0, y0 = int(np.clip(cx - h, 0, img.shape[0] - 2 * h)), int(np.clip(cy - h, 0, img.shape[1] - 2 * h)); cr = lambda a: a[x0:x0 + 2 * h, y0:y0 + 2 * h]
        assert z==meta['slice']
        meta['display_crop_xy']=[x0,y0,int(2*h),int(2*h)]
        maps3=np.load(maps/(key+'.npz'))
        row_y=H-5-size-i*(size+4.4)
        fig.text(3.15/W,(row_y+size/2)/H,'P'+str(int(q*100)),va='center',ha='center',rotation=90,weight='bold')
        for j,title in enumerate(titles):
            left=6.8+j*19.2
            ax=fig.add_axes([left/W,row_y/H,size/W,size/H])
            ax.set_axis_off()
            if not i:
                fig.text((left+size/2)/W,(H-2.45)/H,title,fontsize=7.05,weight='bold',va='center',ha='center')
            if j>=3 and meta['max_before_scaling'][regions[j-3]]=='no predicted region':
                ax.text(.5,.5,'no predicted\nregion',ha='center',va='center',fontsize=7)
                continue
            ax.imshow(cr(img).T,cmap='gray',origin='lower',vmin=0,vmax=1)
            if j in (1,2):
                sl=cr(to_labels(*(greg if j==1 else kreg))[:,:,z]).T
                rgba=np.zeros(sl.shape+(4,))
                for v,col in COL.items():rgba[sl==v]=col+(.62,)
                ax.imshow(rgba,origin='lower')
                if j==2:fig.text((left+size/2)/W,(row_y-2.15)/H,f'{mean:.3f}',ha='center',va='center',fontsize=8)
            elif j>=3:
                a=maps3[regions[j-3]]
                assert a.shape==img3.shape and np.isfinite(a).all() and a.min()==0 and a.max()==1
                display=cr(a[:,:,z]).T
                meta.setdefault('slice_max',{})[regions[j-3]]=float(display.max())
                ax.imshow(display,cmap='jet',origin='lower',vmin=0,vmax=1,alpha=.5)
        print(key,mean,meta['display_crop_xy'],meta['slice_max'])
    fig.legend(handles=[Patch(fc=COL[1],label='Necrotic core'),Patch(fc=COL[2],label='Oedema'),Patch(fc=COL[4],label='Enhancing tumour')],
               frameon=False,loc='center',ncol=3,bbox_to_anchor=(.505,9/H),fontsize=7.6,handletextpad=.5,handlelength=1.35,columnspacing=1.5)
    fig.text(42/W,3.4/H,'Grad-CAM (normalised)',ha='right',va='center',fontsize=7.5)
    cax=fig.add_axes([49/W,2.3/H,60/W,2.25/H])
    cb=fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0,1),cmap='jet'),cax=cax,orientation='horizontal',ticks=[])
    cb.outline.set_linewidth(.35)
    for lab,pos in [('0',46.5),('1',111.5)]:fig.text(pos/W,3.4/H,lab,fontsize=7.5,va='center',ha='center')
    fig.savefig(OUT/'gradcam_original_layout.pdf',dpi=300)
    save(log)
if __name__=='__main__':draw()
