"""Respaldar y verificar un staging local después de cada sesión de laboratorio."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey.checkpoint_backup import backup
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,required=True);p.add_argument('--destination',type=Path,required=True)
p.add_argument('--config',type=Path);p.add_argument('--retain-generations',type=int,default=2)
a=p.parse_args();r=backup(a.source,a.destination,config_path=a.config,retain_generations=a.retain_generations)
print(json.dumps({'generation':r['generation'],'cells':r['cells'],'files':len(r['files'])},indent=2))
