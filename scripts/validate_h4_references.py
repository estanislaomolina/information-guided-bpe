"""Evaluar detectores CPU sobre referencias externas de desarrollo fijadas."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey.h4_reference_validation import evaluate
from information_guided_bpe.survey.h4_model_identity import verify

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 verify(ROOT)
 evaluate(a.references,a.output,json.loads((ROOT/'configs/h4_reference_validation_v1.json').read_text()),json.loads((ROOT/'configs/h4_models_preparation_v1.json').read_text()))
if __name__=='__main__':main()
