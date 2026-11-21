"""Agrupar el pool reservado autorizado, sin train ni evaluación predictiva."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey.reserve_preparation import prepare_candidate_pool
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',type=Path,default=ROOT/'configs/reserve_preparation_v1.json')
p.add_argument('--raw-root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();prepare_candidate_pool(json.loads(a.config.read_text()),a.raw_root,a.output)
