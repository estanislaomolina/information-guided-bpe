"""Contar NER en train completo, CPU y reanudación por transacciones."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey.entity_frequency import count_train
from information_guided_bpe.survey.dolma_disk import sha
from information_guided_bpe.survey.h4_model_identity import verify

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--max-seconds',type=int,default=3600);a=p.parse_args()
 config=json.loads((ROOT/'configs/h4_models_preparation_v1.json').read_text());manifest=json.loads((ROOT/'docs/datos/dolma_scale_main_v1_manifest.json').read_text())
 verify(ROOT,language=False)
 progress=a.output/'progress.json'
 if progress.exists():
  if json.loads(progress.read_text())['identity']['input_sha256']!=manifest['splits']['train']['sha256']:
   raise ValueError('El conteo previo no corresponde al train del manifiesto')
 elif sha(ROOT/config['frequency']['train_path'])!=manifest['splits']['train']['sha256']:
  raise ValueError('Train distinto del manifiesto')
 started=time.perf_counter()
 result=count_train(ROOT/config['frequency']['train_path'],a.output,config,workers=a.workers,max_seconds=a.max_seconds,expected_documents=manifest['splits']['train']['fragments'],expected_text_bytes=manifest['splits']['train']['bytes']['en'])
 attempt=dict(wall_seconds_including_hash_and_worker_drain=time.perf_counter()-started,documents_committed=result['documents'],status=result['status'])
 with (a.output/'attempts.jsonl').open('a') as handle:handle.write(json.dumps(attempt)+'\n')
 print(json.dumps({**result,'last_attempt':attempt},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
