"""Preparar modelos/plantillas H4 en CPU; no evaluar calidad sin gold externo."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey.h4_preparation import prepare

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 result=prepare(ROOT,a.output,json.loads((ROOT/'configs/h4_models_preparation_v1.json').read_text()))
 print(json.dumps({k:result[k] for k in ('status','versions','sample_documents','sample_groups','sample_text_bytes','observed_predictions','functional_cases','observed_entity_types_in_train_probe','independently_annotated_documents','quality','seconds','peak_rss_bytes','gpu_used')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
