"""Preparar un piloto acotado de Dolma. Corpus y prefijos quedan solo en data/.

python scripts/prepare_dolma_pilot.py --stage all
La configuración fija rangos HTTP, fuentes, agrupación, deduplicación y bytes.
No descarga fuentes reservadas y no entrena modelos.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey import dolma_pilot

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/dolma_pilot_v1.json'))
    parser.add_argument('--stage',choices=('download','prepare','all'),default='all')
    args=parser.parse_args();config=json.loads((ROOT/args.config).read_text())
    for stage in (('download','prepare') if args.stage=='all' else (args.stage,)):
        result=getattr(dolma_pilot,stage)(ROOT,config)
        summary={'stage':stage,'compressed_bytes':result.get('compressed_bytes'),
                 'splits':{k:{'bytes':v['bytes'],'documents':v['fragments'],'groups':len(v['groups'])}
                           for k,v in result.get('splits',{}).items()}}
        print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
