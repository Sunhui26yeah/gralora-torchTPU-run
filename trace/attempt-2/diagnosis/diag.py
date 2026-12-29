import sys,os,time,torch,copy
sys.path.insert(0,os.path.expanduser('~/gralora/repo'))
from utils.tpu_utils import _LossOnly
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import GraloraConfig,get_peft_model
NL=int(os.environ.get('NL','4'))
tok=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B',padding_side='left')
base=AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B',attn_implementation='eager',torch_dtype=torch.bfloat16); base.config.use_cache=False
base.model.layers=base.model.layers[:NL]
def build(drop,gc,dtype):
    set_seed(42); m=get_peft_model(copy.deepcopy(base),GraloraConfig(r=64,gralora_alpha=128,gralora_dropout=drop,gralora_k=4,hybrid_r=0,task_type='CAUSAL_LM',target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"])); m.enable_input_require_grads()
    m=m.to(dtype).train()
    if gc: m.gradient_checkpointing_enable({"use_reentrant":False})
    return m
T=["Below is an instruction that describes a task. The capital of France is Paris and the river is the Seine. "*3,"Please choose the correct answer: water freezes at zero degrees."]
b=tok(T,return_tensors='pt',padding='max_length',max_length=64,truncation=True); ids,am=b['input_ids'],b['attention_mask']; lab=ids.masked_fill(am==0,-100)
def run(name,drop,gc,dev,comp,dtype=torch.bfloat16,ref=None,pad=True):
    t=time.time(); m=build(drop,gc,dtype).to(dev); f=_LossOnly(m)
    if comp: f=torch.compile(f,backend='tpu',dynamic=False)
    a=(ids,am,lab) 
    l=f(*[x.to(dev) for x in a]); l.backward()
    g={n:p.grad.float().cpu() for n,p in m.named_parameters() if p.grad is not None}
    nb=sum(v.square().sum() for n,v in g.items() if 'gralora_B' in n).sqrt().item(); na=sum(v.square().sum() for n,v in g.items() if 'gralora_A' in n).sqrt().item()
    s=f'{name:34s} loss {l.item():.5f} |gB| {nb:.4f} |gA| {na:.5f}'
    if ref:
        d=sum((g[n]-ref[n]).square().sum() for n in g).sqrt()/sum(v.square().sum() for v in ref.values()).sqrt(); s+=f' relerr {d.item():.4f}'
        w=sorted(((g[n]-ref[n]).norm()/(ref[n].norm()+1e-9)).item() for n in g if 'gralora_B' in n); s+=f' worstB {w[-1]:.3f} medB {w[len(w)//2]:.3f}'
    print(s,f'{time.time()-t:.0f}s',flush=True); return g
r=run('cpu fp32',0.0,False,'cpu',False,torch.float32)
for name,drop,gc,comp in (('tpu compiled nogc nodrop',0.0,False,True),('tpu compiled gc nodrop',0.0,True,True),('tpu compiled nogc drop',0.05,False,True),('tpu compiled gc drop',0.05,True,True),('tpu eager nogc nodrop',0.0,False,False)):
    try: run(name,drop,gc,'tpu',comp,ref=r)
    except Exception as e: print(name,'EXC',repr(e)[:300],flush=True)
print('DIAG_DONE')
