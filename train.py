import argparse, json, math, random, time
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from tqdm.auto import tqdm
from experiment_utils import (
    check_manifest, data_manifest, metrics, prepare_manifest, read_splits,
    record_run, select_threshold, write_test_results,
)

class Pairs(Dataset):
    def __init__(self,df): self.rows=df[['text_a','text_b','label']].values.tolist()
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

def write_epoch_results(out, history, model, tok):
    best = max(history, key=lambda row: row['f1'])
    if best is history[-1]:
        model.save_pretrained(out / 'best')
        tok.save_pretrained(out / 'best')
        info = {'threshold': best['threshold'], 'epoch': best['epoch'], 'val_f1': best['f1']}
        (out / 'best_threshold.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    (out / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')

def main():
    a=argparse.ArgumentParser(); a.add_argument('--splits',default='data/splits'); a.add_argument('--output',default='runs/e3'); a.add_argument('--model',default='hfl/chinese-roberta-wwm-ext'); a.add_argument('--epochs',type=int,default=3); a.add_argument('--batch-size',type=int,default=8); a.add_argument('--accum',type=int,default=4); a.add_argument('--max-length',type=int,default=256); a.add_argument('--lr',type=float,default=2e-5); a.add_argument('--seed',type=int,default=42); a.add_argument('--weighted',action='store_true'); args=a.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / '.train.lock', timeout=0):
        train(args, out)

def train(args, out):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); amp=device.type=='cuda'
    if amp: torch.cuda.manual_seed_all(args.seed)
    print('Device:',device,torch.cuda.get_device_name(0) if amp else '', 'CUDA AMP:',amp,flush=True)
    checkpoint = out / 'checkpoint.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint.exists() else None
    if state is not None:
        if state['args'] != vars(args) or state['device'] != device.type:
            raise ValueError('Resume with the original training arguments and device type.')
    elif (out/'history.json').exists() or (out/'best').exists():
        raise FileExistsError(f'{out} has results without a checkpoint; use a new --output directory')
    current_manifest = data_manifest(args.splits)
    if state is not None and state.get('data_manifest') is not None:
        check_manifest(state['data_manifest'], current_manifest)
    prepare_manifest(out, current_manifest, resumed=state is not None)
    data = read_splits(args.splits)
    # Legacy checkpoints remain loadable, but their original data hashes are unknown.
    recorded_manifest = current_manifest if (out / 'data_manifest.json').exists() else None
    if state is not None and state.get('data_manifest') is not None:
        recorded_manifest = state['data_manifest']
    with record_run(
        out, device, resumed_from_epoch=state['history'][-1]['epoch'] if state else 0,
        cuda_amp=amp, gpu=torch.cuda.get_device_name(0) if amp else None,
        observed_data_manifest=current_manifest,
        original_data_hashes_recorded=recorded_manifest is not None,
    ):
        fit(args, out, data, state, device, amp, recorded_manifest)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def fit(args, out, data, state, device, amp, recorded_manifest):
    checkpoint = out / 'checkpoint.pt'
    tok=AutoTokenizer.from_pretrained(args.model)
    def collate(rows):
        aa,bb,yy=zip(*rows); x=tok(list(aa),list(bb),padding=True,truncation=True,max_length=args.max_length,return_tensors='pt'); return x,torch.tensor(yy,dtype=torch.long)
    loader={s:DataLoader(Pairs(d),batch_size=args.batch_size,shuffle=(s=='train'),collate_fn=collate,pin_memory=amp,num_workers=0) for s,d in data.items()}
    model=AutoModelForSequenceClassification.from_pretrained(args.model,num_labels=2,id2label={0:'NON_DUPLICATE',1:'DUPLICATE'},label2id={'NON_DUPLICATE':0,'DUPLICATE':1}).to(device)
    count=data['train'].label.value_counts(); weight=torch.tensor([1.,float(count[0]/count[1])],device=device) if args.weighted else None
    criterion=torch.nn.CrossEntropyLoss(weight=weight)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    steps=math.ceil(len(loader['train'])/args.accum)*args.epochs
    sched=get_linear_schedule_with_warmup(opt,int(steps*.1),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    def ctx(): return torch.autocast('cuda',dtype=torch.float16) if amp else nullcontext()
    def evaluate(split):
        model.eval(); ys=[]; ps=[]
        with torch.inference_mode():
            for x,y in tqdm(loader[split],desc=split,leave=False):
                with ctx(): logits=model(**{k:v.to(device) for k,v in x.items()}).logits
                ps.extend(logits.float().softmax(-1)[:,1].cpu().numpy()); ys.extend(y.numpy())
        return np.array(ys),np.array(ps)
    config=vars(args)|{'device':str(device),'gpu':torch.cuda.get_device_name(0) if amp else None,'class_weights':weight.tolist() if weight is not None else None,'train_labels':{str(k):int(v) for k,v in count.items()}}
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    history = []
    start_epoch = 1
    device_rng = {'cuda': torch.cuda, 'mps': torch.mps}.get(device.type)
    if state is not None:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng'])
        if device_rng is not None:
            device_rng.set_rng_state(state['device_rng'])
        history = state['history']
        start_epoch = history[-1]['epoch'] + 1
        del state
        write_epoch_results(out, history, model, tok)
        print(f'Resumed after epoch {start_epoch - 1}.', flush=True)

    for epoch in range(start_epoch,args.epochs+1):
        synchronize(device)
        epoch_started = time.perf_counter()
        model.train(); opt.zero_grad(set_to_none=True); loss_total=0.; seen=0
        n=len(loader['train'])
        for i,(x,y) in enumerate(tqdm(loader['train'],desc=f'Epoch {epoch}/{args.epochs}'),1):
            y=y.to(device); x={k:v.to(device) for k,v in x.items()}
            group_steps=min(args.accum,n-((i-1)//args.accum)*args.accum)
            with ctx(): loss=criterion(model(**x).logits,y)
            scaler.scale(loss/group_steps).backward(); loss_total+=loss.item()*len(y); seen+=len(y)
            if i%args.accum==0 or i==n:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scale_before=scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale()>=scale_before: sched.step()
                opt.zero_grad(set_to_none=True)
        synchronize(device)
        train_seconds = time.perf_counter() - epoch_started
        validation_started = time.perf_counter()
        y,p=evaluate('val'); t=select_threshold(y,p); m=metrics(y,p,t)
        m.update(epoch=epoch,train_loss=loss_total/seen,default_threshold_f1=metrics(y,p,.5)['f1'])
        synchronize(device)
        m.update(train_seconds=train_seconds,
                 validation_seconds=time.perf_counter() - validation_started,
                 epoch_seconds=time.perf_counter() - epoch_started)
        history.append(m)
        # Commit the checkpoint first so an interrupted export can be repeated on resume.
        pending = checkpoint.with_suffix('.pt.tmp')
        torch.save({
            'args': vars(args), 'device': device.type, 'history': history,
            'data_manifest': recorded_manifest,
            'model': model.state_dict(), 'optimizer': opt.state_dict(),
            'scheduler': sched.state_dict(), 'scaler': scaler.state_dict(),
            'rng': torch.get_rng_state(),
            'device_rng': device_rng.get_rng_state() if device_rng is not None else None,
        }, pending)
        pending.replace(checkpoint)
        write_epoch_results(out, history, model, tok)
        print(json.dumps(m,ensure_ascii=False),flush=True)
    threshold = max(history, key=lambda row: row['f1'])['threshold']
    del model,opt,sched,scaler
    if amp: torch.cuda.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(out/'best').to(device)
    y,p=evaluate('test'); test=write_test_results(out, data['test'], p, threshold)
    print(json.dumps(test,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
