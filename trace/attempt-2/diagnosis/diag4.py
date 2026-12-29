import sys,os,time,torch,copy,math
sys.path.insert(0,os.path.expanduser('~/gralora/repo'))
from utils.tpu_utils import _LossOnly
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.models.qwen2 import modeling_qwen2 as q
from peft import GraloraConfig,get_peft_model
from datasets import load_from_disk
from finetune_commonsense import generate_prompt
tok=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B',padding_side='left'); d=load_from_disk('data/zwhe99/commonsense_170k')['train']
D=d.shuffle(seed=42); S=[generate_prompt(D[i]) for i in range(192)]
def mb(k):
    b=tok([x+tok.eos_token for x in S[2*k:2*k+2]],return_tensors='pt',padding=True,pad_to_multiple_of=128,max_length=256,truncation=True); return b['input_ids'],b['attention_mask'],b['input_ids'].masked_fill(b['attention_mask']==0,-100)
MB=[mb(k) for k in range(48)]
def run(name,impl,dev,dtype,ref=None,prec='medium',patch=None,comp=False):
    t=time.time(); torch.set_float32_matmul_precision(prec)
    base=AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B',attn_implementation=impl,torch_dtype=torch.bfloat16); base.config.use_cache=False
    set_seed(42); m=get_peft_model(base,GraloraConfig(r=64,gralora_alpha=128,gralora_dropout=0.0,gralora_k=4,hybrid_r=0,task_type='CAUSAL_LM',target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"])); m.enable_input_require_grads()
    m=m.to(dtype).to(dev).train()
    if patch: patch(m)
    f=_LossOnly(m); f=torch.compile(f,backend='tpu',dynamic=False) if comp else f
    tot=0.
    for a in MB:
        l=f(*[x.to(dev) for x in a])/48; l.backward(); tot+=l.item()
    l=torch.tensor(tot)
    g={n:p.grad.float().cpu() for n,p in m.named_parameters() if p.grad is not None and 'gralora_B' in n}
    s=f'{name:30s} loss {l.item():.5f} |gB| {sum(v.square().sum() for v in g.values()).sqrt().item():.3f}'
    if ref: s+=f' relerr {(sum((g[n]-ref[n]).square().sum() for n in g).sqrt()/sum(v.square().sum() for v in ref.values()).sqrt()).item():.3f}'
    print(s,f'{time.time()-t:.0f}s',flush=True); return g
def fp32scores(m):
    orig=torch.matmul
    def forward(self,hidden_states,attention_mask=None,position_ids=None,past_key_value=None,output_attentions=False,use_cache=False,cache_position=None):
        B,L,_=hidden_states.shape
        qs,ks,vs=[p(hidden_states).view(B,L,-1,self.head_dim).transpose(1,2) for p in (self.q_proj,self.k_proj,self.v_proj)]
        cos,sin=self.rotary_emb(vs,seq_len=L); qs,ks=q.apply_rotary_pos_emb(qs,ks,cos,sin,position_ids)
        ks=q.repeat_kv(ks,self.num_key_value_groups); vs=q.repeat_kv(vs,self.num_key_value_groups)
        w=torch.matmul(qs.float(),ks.float().transpose(2,3))/math.sqrt(self.head_dim)+attention_mask.float()
        w=torch.softmax(w,-1); o=torch.matmul(w,vs.float()).to(qs.dtype)
        return self.o_proj(o.transpose(1,2).reshape(B,L,-1)),None,past_key_value
    for l in m.get_base_model().model.layers: l.self_attn.forward=forward.__get__(l.self_attn)
from utils.tpu_attention import use_flash_attention_numerics as U
fa=lambda m:U(m.get_base_model())
R=run('tpu fp32 highest, flash-like','eager','tpu',torch.float32,None,'highest',fa)
B=torch.bfloat16
for a in (('tpu bf16 flash-like medium','eager','tpu',B,R,'medium',fa),('tpu bf16 flash-like highest','eager','tpu',B,R,'highest',fa),('tpu bf16 eager','eager','tpu',B,R)):
    try: run(*a)
    except Exception as e: print(a[0],'EXC',repr(e)[:300],flush=True)
print('DIAG_DONE')
