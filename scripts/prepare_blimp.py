"""Congelar el dataset oficial BLiMP; solo integridad, sin puntuar modelos."""
from __future__ import annotations
import argparse,hashlib,json,sys,urllib.request,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey import blimp
from information_guided_bpe.survey.dolma_disk import _json as write_json
REVISION='3e56b06fcabca9b30822fc66435fca6b1aa40bb1'
URL=f'https://raw.githubusercontent.com/alexwarstadt/blimp/{REVISION}/BLiMP.zip'


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True);target=a.output/'BLiMP.zip'
 if not target.exists():
  with urllib.request.urlopen(URL,timeout=60) as response:raw=response.read(16*2**20+1)
  if len(raw)>16*2**20:raise ValueError('ZIP supera límite de adquisición16MiB')
  target.write_bytes(raw)
 data=a.output/'data';data.mkdir(exist_ok=True)
 with zipfile.ZipFile(target) as archive:
  names=set()
  for item in archive.infolist():
   path=PurePosixPath(item.filename)
   if path.suffix!='.jsonl' or '__MACOSX' in path.parts or path.name.startswith('._'):continue
   if '..' in path.parts or path.is_absolute() or path.name in names:raise ValueError('Miembro de ZIP ambiguo')
   names.add(path.name);(data/path.name).write_bytes(archive.read(item))
 readme_url=f'https://raw.githubusercontent.com/alexwarstadt/blimp/{REVISION}/README.md'
 readme=urllib.request.urlopen(readme_url,timeout=30).read();(a.output/'UPSTREAM_README.md').write_bytes(readme)
 if b'https://creativecommons.org/licenses/by/4.0/' not in readme:raise ValueError('Licencia oficial no verificada')
 pairs=blimp.load_pairs(data,allow_identical=True);manifest=blimp.manifest(data)
 if len(pairs)!=67000 or manifest['paradigms']!=67:raise ValueError('Distribución oficial inesperada')
 result=dict(format='blimp_dataset_v1',source='https://github.com/alexwarstadt/blimp',revision=REVISION,
   archive_url=URL,archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),archive_bytes=target.stat().st_size,
   license='CC-BY-4.0',license_evidence_url=readme_url,license_evidence_sha256=hashlib.sha256(readme).hexdigest(),
   dataset=manifest,split='future_final_capability_evaluation',predictive_evaluation_opened=False,
   models_evaluated=False,identical_pairs=sum(p['good']==p['bad'] for p in pairs),
   identical_pair_policy='preserve upstream texts and score as tie (0.5)',development='synthetic fixtures only; official pairs not used to tune models or tokenizers')
 write_json(a.output/'manifest.json',result)
 print(json.dumps({k:v for k,v in result.items() if k!='dataset'},indent=2));print('Pares:',len(pairs),'| paradigmas:',manifest['paradigms'])
if __name__=='__main__':main()
