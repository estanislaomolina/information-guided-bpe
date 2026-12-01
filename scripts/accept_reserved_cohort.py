"""Aceptar el pool reservado solo después del cruce principal completo."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey.reserve_acceptance import accept


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw-root','pool','main-audit','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    policy=json.loads((ROOT/'configs/reserve_acceptance_v1.json').read_text())
    accept(ROOT,args.raw_root,args.pool,args.main_audit,args.output,policy)


if __name__=='__main__':
    main()
