"""Model wrapper classes, copied verbatim from the locked runners. Do not edit.
classes(b, m): reports/_PILOT_S2/pilot_runner.py ; masked_class(base): reports/_PILOT_S3/pilot_s3_p0.py
"""
import torch
from torch import nn

SEED = 42


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def classes(b,m):
    class PB2S(b.B2UNet):
        # Two 1x1 output channels via separate parallel convolutions. Preserves old
        # head keys and permits independent LR without masking optimizer state.
        def __init__(self,gn_std):
            super().__init__(gn_std)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED);self.support_head=nn.Conv2d(32,1,1)
        def forward(self,gn_hpf):
            if gn_hpf.ndim==4 and gn_hpf.shape[1]==1: gn_hpf=gn_hpf[:,0]
            need(gn_hpf.ndim==3 and gn_hpf.shape[-2:]==(64,64),'B2_INPUT')
            mask=self.disk_mask.to(gn_hpf.device)
            need(torch.isfinite(gn_hpf[:,mask]).all().item(),'B2_NONFINITE')
            clean=torch.where(mask[None],gn_hpf,torch.zeros_like(gn_hpf))
            x=torch.stack((clean/self.gn_std,mask.expand(len(gn_hpf),-1,-1).to(clean.dtype)),dim=1)
            skips=[]
            for block in self.down:
                x=block(x);skips.append(x);x=self.pool(x)
            x=self.middle(x)
            for trans,block,skip in zip(self.up_transpose,self.up,reversed(skips)):
                x=trans(x);need(x.shape[-2:]==skip.shape[-2:],'B2_SKIP');x=block(torch.cat((skip,x),dim=1))
            y=self.head(x)[:,0];s=self.support_head(x)[:,0]
            return torch.where(mask[None],y,torch.zeros_like(y)),torch.where(mask[None],s,torch.zeros_like(s))
    class PMSFS(m.MSFEIT):
        def __init__(self,**kw):
            super().__init__(**kw);d=int(self.config['d_model'])
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                self.support_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.GELU(),nn.Linear(128,1))
        def decode_pair(self,latent,xy,chunk=None):
            if xy.ndim==2:xy=xy.unsqueeze(0).expand(latent.shape[0],-1,-1)
            need(xy.ndim==3 and xy.shape[0]==latent.shape[0] and xy.shape[-1]==2,'MSF_QUERY')
            y=[];s=[];chunk=int(chunk or self.query_chunk)
            for first in range(0,xy.shape[1],chunk):
                q=self.query_mlp(self.fourier(xy[:,first:first+chunk,:]))
                for block in self.decoder_cross:q=block(q,latent)
                y.append(self.decoder_head(q).squeeze(-1));s.append(self.support_head(q).squeeze(-1))
            need(bool(y),'MSF_EMPTY_QUERY')
            return torch.cat(y,1),torch.cat(s,1)
        def forward(self,z,xy=None,*,channel_ids=None,v_ref=None,query_chunk=None):
            latent=self.encode(z,channel_ids=channel_ids,v_ref=v_ref)
            if xy is not None:return self.decode_pair(latent,xy,query_chunk)
            pair=self.decode_pair(latent,self.coords64,query_chunk);out=[]
            for active in pair:
                dense=active.new_zeros((len(z),64,64));dense[:,self.mask64]=active;out.append(dense)
            return tuple(out)
    return PB2S,PMSFS


def masked_class(base):
    import torch
    class MaskedMSF(base):
        def encode(self,z,*,channel_ids=None,v_ref=None,key_padding_mask=None):
            if key_padding_mask is None:
                return super().encode(z,channel_ids=channel_ids,v_ref=v_ref)
            need(z.ndim==2 and z.shape[1]==208,'MASKED_Z_SHAPE')
            mask=key_padding_mask.to(device=z.device);need(mask.dtype==torch.bool,'MASK_DTYPE')
            if mask.ndim==1:mask=mask.unsqueeze(0).expand(len(z),-1)
            need(mask.shape==z.shape and not bool(mask.all(1).any()),'MASK_SHAPE_OR_ALL_BAD')
            if not bool(mask.any()):return super().encode(z,channel_ids=channel_ids,v_ref=v_ref)
            need(not self.ref_token and v_ref is None,'MASKED_REF_TOKEN_UNAUTHORIZED')
            z=z.masked_fill(mask,0.);need(bool(torch.isfinite(z).all()),'MASKED_Z_NONFINITE')
            ids=self._ids(channel_ids,len(z),z.device);tok=self._embed_token(z,ids,0)
            latent=self.latents.unsqueeze(0).expand(len(z),-1,-1);block=self.encoder_cross
            # Exact original residual path, changing only the attention mask.
            q=block.norm_query(latent);kv=block.norm_context(tok)
            latent=latent+block.attn(q,kv,kv,key_padding_mask=mask,need_weights=False)[0]
            latent=latent+block.ff(block.norm_ff(latent))
            for sb in self.encoder_self:latent=sb(latent)
            return latent
        def forward(self,z,xy=None,*,channel_ids=None,v_ref=None,query_chunk=None,key_padding_mask=None):
            if key_padding_mask is None:return super().forward(z,xy,channel_ids=channel_ids,v_ref=v_ref,query_chunk=query_chunk)
            latent=self.encode(z,channel_ids=channel_ids,v_ref=v_ref,key_padding_mask=key_padding_mask)
            dense=xy is None;xy=self.coords64 if dense else xy
            is_support=hasattr(self,'decode_pair')
            outputs=self.decode_pair(latent,xy,query_chunk) if is_support else (self.decode(latent,xy,query_chunk),)
            if dense:
                mapped=[]
                for a in outputs:
                    im=a.new_zeros((len(z),64,64));im[:,self.mask64]=a;mapped.append(im)
                outputs=tuple(mapped)
            return outputs if is_support else outputs[0]
    return MaskedMSF
