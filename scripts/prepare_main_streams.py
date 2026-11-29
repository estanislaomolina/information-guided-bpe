"""Preparar los cuatro flujos completos y contar FLOPs sin instanciar modelos.

La configuración es la propuesta principal de #13/#15. Cada regla escribe su
flujo compacto compartible entre semillas. Los archivos completos se reutilizan
solo tras verificar hashes; una interrupción conserva las reglas ya terminadas.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey import scale,scale_preflight,scale_run,tokenizers


def save(path,value):
    part=path.with_suffix(path.suffix+'.part')
    part.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    part.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--rule',choices=scale_preflight.RULES)
    a=p.parse_args()
    output=a.output_root.resolve();output.mkdir(parents=True,exist_ok=True)
    spec=json.loads((ROOT/'configs/scale_main_preflight_v1.json').read_text())
    manifest=json.loads((ROOT/spec['corpus_manifest']).read_text())
    train=manifest['splits']['train']
    config=dict(train_path=str(ROOT/spec['corpus_root']/'train.jsonl'),language='en',
                output_root=str(output),pretokenization='gpt2',base_train_bytes=train['bytes']['en'],epochs=1,
                batch_size=8,encode_block_tokens=1<<20)
    if a.rule:
        path=ROOT/'outputs/tokenizers_main_selection_v1/final'/f'{a.rule}_32768.json'
        evidence=json.loads((ROOT/spec['tokenizer_evidence']).read_text())
        expected=next(x['sha256'] for x in evidence['final_artifacts'] if x['file'].endswith('/'+path.name))
        if scale_run.file_sha256(path)!=expected:raise ValueError('Tokenizador incompatible')
        tok=tokenizers.load_tokenizer(path)
        started=time.perf_counter()
        print('Codificando train completo:',a.rule,flush=True)
        stream,meta=scale_run.encoded_train(ROOT,config,tok,expected,train['sha256'],train['fragments'],train['bytes']['en'])
        context=scale.MODEL_LADDER['xl']['context'];batch=config['batch_size']
        steps=(len(stream)-2)//(context*batch)+1
        positions=scale_run.positions_after_step(len(stream),context,batch,steps)
        result=dict(rule=a.rule,status='complete',manifest_sha256=spec['manifest_sha256'],train_sha256=train['sha256'],
          tokenizer_sha256=expected,train_unique_bytes=train['bytes']['en'],documents=train['fragments'],groups=train['group_count'],
          stream=meta,steps=steps,positions=positions,train_flops=positions*scale.flops_per_token(scale.MODEL_LADDER['xl'],32768),
          epochs=1,context=context,batch_size=batch,seconds=time.perf_counter()-started,
          peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,device='cpu',gpu_used=False)
        save(output/(a.rule+'_stream.json'),result)
        print(json.dumps({k:v for k,v in result.items() if k!='stream'}),flush=True)
        return
    # Reutilizar auditoría interna solo después de volver a verificar todos los miembros.
    verified=scale_preflight.check_inputs(ROOT,spec)
    receipt=dict(status='running',recorded_at_utc=datetime.now(timezone.utc).isoformat(),inputs=verified,
      python=platform.python_version(),commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
      source_sha256={str(x.relative_to(ROOT)):scale_run.file_sha256(x) for x in [Path(__file__),*sorted((ROOT/'src/information_guided_bpe').rglob('*.py'))]},
      scope='Full-stream CPU accounting; no model training or predictive evaluation')
    save(output/'preparation.json',receipt)
    children=[]
    try:
        for rule in scale_preflight.RULES:
            log=(output/(rule+'.log')).open('a')
            child=subprocess.Popen([sys.executable,str(Path(__file__)),'--output-root',str(output),'--rule',rule],stdout=log,stderr=subprocess.STDOUT)
            children.append((rule,child,log))
        failures=[]
        for rule,child,log in children:
            code=child.wait();log.close()
            if code:failures.append(dict(rule=rule,returncode=code))
        if failures:raise RuntimeError(str(failures))
        rows=[json.loads((output/(r+'_stream.json')).read_text()) for r in scale_preflight.RULES]
        ref=next(x['train_flops'] for x in rows if x['rule']=='bpe')
        for r in rows:r['relative_flops_gap']=r['train_flops']/ref-1
        receipt.update(status='complete',rows=rows,gpu_used=False)
        save(output/'preparation.json',receipt)
        print(json.dumps({'status':'complete','relative_gaps':{r['rule']:r['relative_flops_gap'] for r in rows}}),flush=True)
    except BaseException as error:
        for _,child,log in children:
            if child.poll() is None:child.terminate()
        for _,child,log in children:child.wait();log.close()
        receipt.update(status='incomplete',error=f'{type(error).__name__}: {error}');save(output/'preparation.json',receipt)
        raise


if __name__=='__main__':main()
