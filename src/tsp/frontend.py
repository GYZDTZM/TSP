"""Image/text evidence extraction using frozen DINOv3, DINOv2, SAM3 and RemoteCLIP.

All paths are supplied explicitly. No experiment folders, GT or dataset-name routing.
The original 512-pixel crop protocol is preserved; arbitrary resizing is not implicit.
"""
from pathlib import Path
import sys
import tempfile
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from .features import features
from .native import NativeDecoder, native_outputs

LAYERS = [2, 5, 8, 11]
TEMPLATES = ['an aerial photograph of {}.', 'a satellite image of {}.', 'an overhead view of {}.']


def validate_spec(spec):
    if not isinstance(spec.get('queries'), list) or not isinstance(spec.get('auxiliary'), list):
        raise ValueError('Expected queries and auxiliary lists.')
    seen, positive, negative = set(), set(), set()
    def words(group):
        if not isinstance(group, list) or not group:
            raise ValueError('Each prompt group must be a nonempty list.')
        for word in group:
            if not isinstance(word, str) or not word.strip() or any(c in word for c in '\r\n,'):
                raise ValueError('Prompt words must be nonempty and contain no commas/newlines.')
        return {' '.join(w.casefold().split()) for w in group}
    for q in spec['queries']:
        if not isinstance(q.get('id'), str) or not q['id'].strip() or q['id'] in seen:
            raise ValueError('Query IDs must be unique nonempty strings.')
        seen.add(q['id'])
        positive |= words(q['sam_words']) | words(q['remote_words'])
    for group in spec['auxiliary']:
        negative |= words(group)
    if positive & negative or (seen and not negative):
        raise ValueError('Use an explicit auxiliary bank disjoint from positive prompts.')


def normalized(images, size=504, clip=False):
    resample = Image.Resampling.BICUBIC if clip else Image.Resampling.BILINEAR
    mean, std = ((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)) if clip else ((.485, .456, .406), (.229, .224, .225))
    x = torch.stack([torch.from_numpy(np.asarray(im.resize((size, size), resample)).copy()).permute(2, 0, 1).float()/255 for im in images])
    return (x-torch.tensor(mean)[:, None, None])/torch.tensor(std)[:, None, None]


def standard_cls(model, batch):
    v = model.visual
    x = v.conv1(batch).flatten(2).transpose(1, 2)
    cls = v.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
    x = torch.cat((cls, x), 1) + v.positional_embedding.to(x.dtype)
    x = v.ln_pre(v.patch_dropout(x)).permute(1, 0, 2)
    for block in v.transformer.resblocks:
        x = block(x)
    return F.normalize((v.ln_post(x.permute(1, 0, 2)[:, 0]) @ v.proj).float(), dim=-1)


class ImageEvidence:
    def __init__(self, weights, seg2change, device='cuda'):
        self.weights, self.external = Path(weights).resolve(), Path(seg2change).resolve()
        self.device = torch.device(device)
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('Raw-image foundation inference requires CUDA; cached TSP evidence also supports CPU.')
        if not (self.external/'seg_model_sam3.py').is_file():
            raise FileNotFoundError('Run scripts/setup_external.py or configure a patched Seg2Change checkout.')
        sys.path.insert(0, str(self.external))

    def head(self):
        from model.ovcd.change_head_fdr_dino import CHead_FPN_FDR
        return CHead_FPN_FDR(768, 64, 2).to(self.device)

    @torch.inference_mode()
    def spatial(self, images):
        import timm
        from safetensors.torch import load_file
        net = timm.create_model('vit_base_patch16_dinov3', pretrained=False, num_classes=0, img_size=576, dynamic_img_size=True)
        net.load_state_dict(load_file(str(self.weights/'dinov3.safetensors')), strict=True)
        net = net.to(self.device).eval()
        with torch.autocast('cuda', dtype=torch.float16):
            v = net.forward_intermediates(normalized(images, 576).to(self.device), indices=LAYERS, norm=True, output_fmt='NCHW', intermediates_only=True)
        ft = torch.stack(v, dim=1).half()[None]
        head = self.head().eval()
        head.load_state_dict(torch.load(self.weights/'cach_dinov3.pt', map_location='cpu', weights_only=True))
        tokens = lambda x: tuple(F.interpolate(x[:, i].float(), (36,36), mode='bilinear', align_corners=False).flatten(2).transpose(1,2) for i in range(4))
        logits = head(tokens(ft[:, 0]), tokens(ft[:, 1]))[0].float()
        p = F.interpolate(logits, (512,512), mode='bilinear', align_corners=True).softmax(1)[:,1:2]
        a, b = [F.normalize(F.interpolate(ft[:, s, -1].float(), (36,36), mode='bilinear', align_corners=False), dim=1) for s in range(2)]
        distance = F.interpolate(1-(a*b).sum(1,keepdim=True), (96,96), mode='bilinear', align_corners=False)
        compact = F.interpolate(p.float(), (96,96), mode='bilinear', align_corners=False)
        result = (p.cpu(), compact[0].cpu(), distance[0].cpu())
        del net, head, ft, v
        torch.cuda.empty_cache()
        return result

    @torch.inference_mode()
    def semantics(self, images, queries):
        from seg_model_sam3 import SegEarthOV3Segmentation
        groups = [q['sam_words'] for q in queries]
        with tempfile.TemporaryDirectory(prefix='tsp-prompts-') as temp:
            path = Path(temp)/'prompts.txt'
            path.write_text('\n'.join(','.join(g) for g in groups)+'\n', encoding='utf8')
            net = SegEarthOV3Segmentation(classname_path=str(path), prob_thd=.1, confidence_threshold=.1,
                slide_stride=512, slide_crop=512, use_vfm=False, version='segearth-ov3', device=self.device,
                checkpoint_path=str(self.weights/'sam3.pt'), bpe_path=str(self.external/'sam3/assets/bpe_simple_vocab_16e6.txt.gz')).eval()
        assert net.query_words == sum(groups, [])
        projection = torch.load(self.weights/'sam_projection.pt', map_location='cpu', weights_only=True)
        ids, offset = [], 0
        for group in groups:
            ids.append(list(range(offset, offset+len(group)))); offset += len(group)
        raw, dense = [], {}
        for im, side in zip(images, ('fa','fb')):
            score, *_ = net._inference_single_view(im)
            raw.append(torch.stack([score[g].amax(0) for g in ids]).half().cpu())
            feat = net._inference_single_view(im, get_feat=True)
            full = F.normalize(F.interpolate(feat[-1].float(), (36,36), mode='bilinear', align_corners=False), dim=1)[0].cpu()
            dense[side] = torch.einsum('dc,chw->dhw', projection, full).half()
        del net
        torch.cuda.empty_cache()
        return torch.stack(raw), dense

    @torch.inference_mode()
    def remote(self, images, queries, auxiliary):
        import open_clip
        if not Path(open_clip.__file__).resolve().is_relative_to(self.external):
            raise RuntimeError('TSP requires the pinned Seg2Change open_clip fork for ClearCLIP dense features.')
        net = open_clip.create_model('ViT-B-32', pretrained=None, force_quick_gelu=True)
        net.load_state_dict(torch.load(self.weights/'remoteclip.pt', map_location='cpu', weights_only=True))
        net = net.eval().to(self.device).half()
        tokenizer = open_clip.get_tokenizer('ViT-B-32')
        groups = [q['remote_words'] for q in queries]+auxiliary
        text = []
        for group in groups:
            prompts = [t.format(w) for w in group for t in TEMPLATES]
            value = net.encode_text(tokenizer(prompts).to(self.device), normalize=True).float()
            text.append(F.normalize(value.mean(0), dim=0))
        text = torch.stack(text); n = len(groups); scores = {}
        for im, suffix in zip(images, ('a','b')):
            value = net.encode_image(normalized([im],512,True).to(self.device).half(), 'ClearCLIP', True, False, True)
            scores['dense_'+suffix] = (value.float()@text.T).transpose(1,2).reshape(n,16,16).cpu().half()
            tiles = [im.crop((x,y,x+256,y+256)) for y in (0,256) for x in (0,256)]
            value = net.encode_image(normalized(tiles,512,True).to(self.device).half(), 'ClearCLIP', True, False, True)
            scores['local_'+suffix] = (value.float()@text.T).transpose(1,2).reshape(2,2,n,16,16).permute(2,0,3,1,4).reshape(n,32,32).cpu().half()
            for size in (64,128):
                crops = [im.crop((x,y,x+size,y+size)) for y in range(0,512,size) for x in range(0,512,size)]
                values = []
                for j in range(0,len(crops),32):
                    batch = normalized(crops[j:j+32],224,True).to(self.device).half()
                    values.append((standard_cls(net,batch)@text.T).cpu())
                scores[f'crop{size}_'+suffix] = torch.cat(values).T.reshape(n,512//size,512//size).half()
        del net
        torch.cuda.empty_cache()
        return scores

    @torch.inference_mode()
    def experts(self, images):
        from model.backbone.dinov2 import DINOv2
        backbone = DINOv2(model_name='base').to(self.device).eval()
        backbone.load_state_dict(torch.load(self.weights/'dinov2.pth', map_location='cpu', weights_only=True))
        result = []
        for name in ('levir','dsifn'):
            net = NativeDecoder(self.head()).eval()
            net.load_state_dict(torch.load(self.weights/f'expert_{name}.pt', map_location='cpu', weights_only=True))
            sides = [[im.crop((x,y,x+256,y+256)) for y in (0,256) for x in (0,256)] for im in images] if name=='levir' else [[im] for im in images]
            fa, fb = [backbone.get_intermediate_layers(normalized(side).to(self.device), LAYERS) for side in sides]
            aa = [layer(v.permute(0,2,1).reshape(len(v),768,36,36)).half().float() for layer,v in zip(net.head.adapterA,fa)]
            bb = [layer(v.permute(0,2,1).reshape(len(v),768,36,36)).half().float() for layer,v in zip(net.head.adapterB,fb)]
            size = (256,256) if name=='levir' else (512,512)
            p = native_outputs(net({'a':aa,'b':bb}),size)[0].softmax(1)[:,1]
            p = p.reshape(2,2,256,256).permute(0,2,1,3).reshape(512,512) if name=='levir' else p[0]
            result.append(p.cpu())
            del net
        del backbone
        torch.cuda.empty_cache()
        return torch.stack(result)[None]

    @torch.inference_mode()
    def __call__(self, paths, spec):
        validate_spec(spec)
        images = [Image.open(p).convert('RGB') for p in paths]
        if len(images)!=2 or any(im.size != (512,512) for im in images):
            raise ValueError('Supply two aligned 512×512 RGB image crops; no implicit resizing or tiling.')
        print('Extracting DINOv3 spatial evidence', flush=True)
        p, compact, distance = self.spatial(images)
        if not spec['queries']:
            return {'p':p, 'x':torch.zeros(1,2,0,24,48,48), 'sam':torch.zeros(1,0,512,512),
                    'fa':torch.zeros(1,64,36,36), 'fb':torch.zeros(1,64,36,36), 'adapted_priors':torch.full((1,2,512,512),.5)}
        print('Extracting SAM3 semantic and visual evidence', flush=True)
        raw, dense = self.semantics(images,spec['queries'])
        print('Extracting RemoteCLIP evidence', flush=True)
        remote = self.remote(images,spec['queries'],spec['auxiliary'])
        k = len(spec['queries'])
        x = features(raw[0].float(),raw[1].float(),compact,distance,{key:v[:k] for key,v in remote.items()},{key:v[k:] for key,v in remote.items()}).half()
        # Original DINOv3 upgrade assigns the two channels after half conversion.
        for channel,value in ((6,compact),(7,distance)):
            x[:,:,channel] = F.interpolate(value[None],(48,48),mode='bilinear',align_corners=False)[0,0]
        print('Extracting frozen NL1/ND2 expert evidence', flush=True)
        prior = self.experts(images)
        return {'p':p,'x':x[None],'sam':raw.float().amax(0)[None], 'fa':dense['fa'][None], 'fb':dense['fb'][None], 'adapted_priors':prior}
