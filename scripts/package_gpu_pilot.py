"""Paquete local reproducible para transferir el piloto al laboratorio.

Incluye código/configuración/notebooks y SOLO los dos corpus candidatos y los
BPE/información de este piloto. Excluye .git, entornos, credenciales, corpus
históricos, checkpoints y archivos sin seguimiento ajenos. El tar queda en
outputs/ y nunca se versiona. --verify comprueba hashes una vez extraído.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.verify:
        metadata=json.loads((ROOT/'BUILD_INFO.json').read_text())
        for name,expected in metadata['files'].items():
            if digest(ROOT/name)!=expected:raise ValueError('Hash incorrecto: '+name)
        print('Paquete verificado:',len(metadata['files']),'archivos; sin diferencias')
        return
    selected=[]
    for directory in ('src','scripts','configs','notebooks'):
        selected.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and not p.is_symlink()
                        and p.suffix in ('.py','.json','.ipynb'))
    selected.extend(ROOT/name for name in ('README.md','AGENTS.md','requirements.txt','data/README.md','outputs/README.md'))
    selected.append(ROOT/'docs/propuesta/Survey_NLP_formato_ACL.pdf')
    for dataset in ('dolma_pilot_v1','dolma_scale_pilot_v1'):
        folder=ROOT/'data'/dataset
        selected.extend(folder/name for name in ('manifest.json','train.jsonl','signal_dev.jsonl','model_dev.jsonl'))
        selected.extend(folder.glob('raw/*.prefix'))
        selected.extend(folder.glob('raw/*.receipt.json'))
    for rule in ('bpe','information'):
        for size in (512,2048,8192,16384,32768):
            selected.append(ROOT/'outputs/pilot_dolma_v1'/f'{rule}_{size}.json')
    selected.extend((ROOT/'outputs/pretokenization_real_v1').glob('*.json'))
    selected=sorted(set(selected))
    if any(not p.is_file() for p in selected):raise ValueError('Faltan artefactos requeridos para transferir el piloto')
    metadata={'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'working_tree_snapshot':True,
              'purpose':'Piloto Dolma/gpt2 para GPU; sin históricos ni credenciales',
              'files':{str(p.relative_to(ROOT)):digest(p) for p in selected}}
    output=ROOT/'outputs/udesa_transfer_v1/igbpe_gpu_pilot.tar.gz';output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
            with tarfile.open(fileobj=compressed,mode='w') as archive:
                for name,data in [*((str(p.relative_to(ROOT)),p.read_bytes()) for p in selected),
                                  ('BUILD_INFO.json',(json.dumps(metadata,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode())]:
                    info=tarfile.TarInfo('information-guided-bpe/'+name);info.size=len(data);info.mode=0o644;info.mtime=0
                    archive.addfile(info,io.BytesIO(data))
    checksum=digest(output)
    output.with_suffix('.sha256').write_text(checksum+'  '+output.name+'\n')
    print('Paquete:',output,'| bytes:',output.stat().st_size,'| archivos:',len(selected),'| SHA256:',checksum)

if __name__=='__main__':main()
