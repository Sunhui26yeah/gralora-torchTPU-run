import sys,time,os,torch
sys.path.insert(0,os.path.expanduser('~/gralora/repo'))
from utils.tpu_utils import _LossOnly, MasterWeightAdamW
from transformers import AutoModelForCausalLM, set_seed
from peft import GraloraConfig,get_peft_model
gc=sys.argv[1]=='gc'; set_seed(42)
m=AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B',attn_implementation='eager',torch_dtype=torch.bfloat16); m.config.use_cache=False
m=get_peft_model(m,GraloraConfig(r=64,gralora_alpha=128,gralora_dropout=0.05,gralora_k=4,hybrid_r=0,task_type='CAUSAL_LM',target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"])); m.enable_input_require_grads()
m=m.bfloat16().to('tpu'); m.train()
if gc: m.gradient_checkpointing_enable({"use_reentrant":False})
f=torch.compile(_LossOnly(m),backend='tpu',dynamic=False)
opt=MasterWeightAdamW([p for p in m.parameters() if p.requires_grad],2e-5,(0.9,0.95))
for L in (256,):
  ids=torch.randint(100,20000,(8,L)); am=torch.ones_like(ids); am[:, :20]=0
  for i in range(3):
    t=time.time(); l=f(ids.to('tpu'),am.to('tpu'),ids.to('tpu')); (l/24).backward(); v=l.item(); torch.accelerator.synchronize(); print(L,i,round(v,4),round(time.time()-t,2),flush=True)
  try: print('mem GB',torch.accelerator.max_memory_allocated()/1e9)
  except Exception as e: print('mem?',repr(e)[:200])
for i in range(3):
  t=time.time(); opt.step(); print('opt',round(time.time()-t,2),opt.last_grad_norm.item(),flush=True)
m.zero_grad(); t=time.time(); m.save_pretrained('/home/huisun/gralora/probe_adapter'); print('saved',round(time.time()-t,1))
