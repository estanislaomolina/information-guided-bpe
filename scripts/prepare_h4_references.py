"""Descargar solo referencias de desarrollo para validar detectores externos."""
import argparse,hashlib,json,sys,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 config=json.loads((ROOT/'configs/h4_reference_validation_v1.json').read_text());a.output.mkdir(parents=True,exist_ok=False)
 files=[]
 def get(url,name,expected=None):
  with urllib.request.urlopen(url,timeout=90) as response:raw=response.read(64*2**20+1)
  if len(raw)>64*2**20:raise ValueError('Referencia supera presupuesto64MiB')
  digest=hashlib.sha256(raw).hexdigest()
  if expected is not None and digest!=expected:raise ValueError('Referencia oficial alterada')
  target=a.output/name;target.write_bytes(raw);files.append(dict(file=name,url=url,bytes=len(raw),sha256=digest));return target
 w=config['wnut'];base=f"https://raw.githubusercontent.com/{w['repository']}/{w['revision']}/"
 readme=get(base+'README.md','WNUT_README.md')
 if b'CC-BY 4.0' not in readme.read_bytes():raise ValueError('Licencia WNUT no verificada')
 get(base+w['file'],'wnut_dev.conll')
 f=config['flores'];readme=get(f"https://huggingface.co/datasets/{f['repository']}/resolve/{f['revision']}/README.md",'FLORES_README.md')
 if b'4.0' not in readme.read_bytes():raise ValueError('Evidencia de licencia FLORES ausente')
 archive_path=get(f['archive_url'],'flores200_dataset.tar.gz',f['archive_sha256']);rows=[]
 with tarfile.open(archive_path,'r:gz') as archive:
  for language,code in f['languages'].items():
   name=f'./flores200_dataset/dev/{language}.dev';member=archive.getmember(name)
   if not member.isfile() or member.size>4*2**20:raise ValueError('Miembro de referencia inesperado')
   raw=archive.extractfile(member).read();target=a.output/f'flores_dev_{language}.txt';target.write_bytes(raw)
   sentences=raw.decode().splitlines()
   if len(sentences)!=f['max_sentences_per_language']:raise ValueError('Cantidad de oraciones oficial inesperada')
   rows.extend(dict(id=f'{language}:{i}',language=code,text=text) for i,text in enumerate(sentences))
   files.append(dict(file=target.name,archive_member=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
 target=a.output/'flores_dev.jsonl';target.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
 files.append(dict(file=target.name,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
 result=dict(format='h4_reference_development_v1',config=config,files=files,acquisition_only=True,models_evaluated=False,main_test_predictively_opened=False)
 (a.output/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print('Referencias de desarrollo listas:',len(rows),'oraciones LID; no devtest extraído')
if __name__=='__main__':main()
