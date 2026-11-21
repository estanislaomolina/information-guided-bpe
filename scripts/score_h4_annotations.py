"""Medir calidad H4 solo sobre anotaciones independientes completas de desarrollo."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe.survey.h4_annotations import score,load_validated
from information_guided_bpe.survey.h4_model_identity import verify

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('template','annotations','output'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();config=json.loads((ROOT/'configs/h4_models_preparation_v1.json').read_text())
 config['expected_template_sha256']=json.loads((ROOT/'docs/datos/h4_real_model_preparation_v1_manifest.json').read_text())['annotations_sha256']
 load_validated(a.template,a.annotations)
 verify(ROOT)
 result=score(a.template,a.annotations,a.output,config);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
