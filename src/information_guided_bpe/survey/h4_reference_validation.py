"""Validación externa de desarrollo con gold humano WNUT/FLORES.

No adapta umbrales/modelos al resultado. La diferencia de dominio y taxonomía
impide convertir un buen resultado externo en certificación de H4 en Dolma.
"""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import resource
import time
from . import detectors
from .dolma_disk import sha


def read_wnut(path:Path):
    sentences=[];tokens=[];tags=[]
    def finish():
        if not tokens:return
        text=' '.join(tokens);offsets=[];position=0
        for token in tokens:offsets.append((position,position+len(token)));position+=len(token)+1
        spans=[];active=None
        for i,tag in enumerate(tags+['O']):
            head,kind=(tag.split('-',1) if '-' in tag else (tag,None))
            if active and (head!='I' or kind!=active[2]):
                spans.append((offsets[active[0]][0],offsets[i-1][1],active[2]));active=None
            if head=='B':active=(i,i,kind)
            elif head=='I' and active is None:raise ValueError('BIO inválido: I sin B compatible')
            elif head not in ('B','I','O'):raise ValueError('Etiqueta BIO desconocida')
        sentences.append(dict(text=text,spans=spans));tokens.clear();tags.clear()
    for line in Path(path).read_text().splitlines():
        if not line.strip():finish();continue
        token,tag=line.rsplit(maxsplit=1);tokens.append(token);tags.append(tag)
    finish();return sentences


def evaluate(folder:Path,output:Path,config:dict,detector_config:dict):
    import spacy
    from lingua import LanguageDetectorBuilder
    from .categories import _char_to_byte
    folder,output=Path(folder),Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['config']!=config:raise ValueError('Protocolo de adquisición distinto')
    for entry in manifest['files']:
        if sha(folder/entry['file'])!=entry['sha256']:raise ValueError('Referencia alterada')
    started=time.perf_counter()
    nlp=spacy.load(detector_config['ner']['model'],disable=['tagger','parser','attribute_ruler','lemmatizer'])
    rows=read_wnut(folder/'wnut_dev.conll');labels=set(config['wnut']['spacy_shared_labels'])
    examples=[];predictions={};exact_tp=exact_fp=exact_fn=0;gold_types=Counter()
    for row,doc in zip(rows,nlp.pipe((r['text'] for r in rows),batch_size=64)):
        offsets=_char_to_byte(row['text'])
        gold=[(offsets[s],offsets[e]) for s,e,label in row['spans']]
        predicted=[(offsets[e.start_char],offsets[e.end_char]) for e in doc.ents if e.label_ in labels]
        detectors.check_spans(row['text'],gold);detectors.check_spans(row['text'],predicted)
        predictions[row['text']]=predicted;examples.append((row['text'],gold))
        a,b=set(predicted),set(gold);exact_tp+=len(a&b);exact_fp+=len(a-b);exact_fn+=len(b-a)
        gold_types.update(label for s,e,label in row['spans'])
    quality=detectors.score_detector(lambda text:predictions[text],examples)
    floor=config['quality_floor']
    passes=(quality['gold_bytes']>=floor['min_gold_bytes'] and quality['precision'] is not None and quality['recall'] is not None
            and quality['precision']>=floor['min_byte_precision'] and quality['recall']>=floor['min_byte_recall'])
    ner=dict(byte_metrics=quality,exact_span_counts={'tp':exact_tp,'fp':exact_fp,'fn':exact_fn},
             exact_span_precision=exact_tp/(exact_tp+exact_fp) if exact_tp+exact_fp else None,
             exact_span_recall=exact_tp/(exact_tp+exact_fn) if exact_tp+exact_fn else None,
             gold_entity_types=dict(gold_types),passes_predeclared_byte_floor=passes,
             global_detector_labels_not_covered_by_shared_taxonomy=sorted(set(detector_config['ner']['labels'])-labels))
    print('WNUT desarrollo:',len(rows),'ejemplos; precisión/recall por byte:',quality['precision'],quality['recall'],'piso:',passes,flush=True)
    ner_seconds=time.perf_counter()-started;tick=time.perf_counter()
    lid=detectors.lingua_classifier(LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build())
    by={};confusion=Counter();binary=Counter();span_examples=[]
    for line in (folder/'flores_dev.jsonl').open():
        row=json.loads(line);gold=row['language'];pred,confidence=lid(row['text'])
        enough=bool(detectors.segments(row['text'],detector_config['language']['min_chars']))
        accepted=enough and pred!='und' and confidence>=detector_config['language']['min_confidence']
        stats=by.setdefault(gold,Counter());stats['sentences']+=1;stats['accepted']+=int(accepted)
        stats['correct_accepted']+=int(accepted and pred==gold);stats['correct_raw']+=int(pred==gold)
        stats['short_abstentions']+=int(not enough);confusion[(gold,pred if accepted else 'abstain')]+=1
        span_examples.append((row['text'],[(0,len(row['text'].encode('utf-8')))] if gold!='en' else []))
        positive=gold!='en';detected=accepted and pred!='en'
        binary['tp' if positive and detected else 'fn' if positive else 'fp' if detected else 'tn']+=1
    per_language={code:dict(v,coverage=v['accepted']/v['sentences'],raw_accuracy=v['correct_raw']/v['sentences'],accepted_accuracy=v['correct_accepted']/v['accepted'] if v['accepted'] else None) for code,v in by.items()}
    byte_metrics=detectors.score_detector(detectors.foreign_language(lid,min_confidence=detector_config['language']['min_confidence'],min_chars=detector_config['language']['min_chars']),span_examples)
    language=dict(foreign_byte_metrics=byte_metrics,per_language=per_language,confusion=[dict(gold=g,predicted=p,count=n) for (g,p),n in sorted(confusion.items())],
                  foreign_vs_english_counts=dict(binary),foreign_precision=binary['tp']/(binary['tp']+binary['fp']) if binary['tp']+binary['fp'] else None,
                  foreign_recall=binary['tp']/(binary['tp']+binary['fn']) if binary['tp']+binary['fn'] else None,
                  scope='monolingual sentences only, not mixed spans or all75languages')
    result=dict(format='h4_reference_validation_v1',status='external_development_evaluated',config=config,
      source_manifest_sha256=sha(folder/'manifest.json'),NER=ner,LID=language,ner_seconds=ner_seconds,lid_seconds=time.perf_counter()-tick,
      seconds=time.perf_counter()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
      in_domain_independent_annotated_documents=0,full_train_entity_frequency_completed=False,
      detector_accepted_for_final_H4=False,predictive_main_test_opened=False,gpu_used=False,
      interpretation='External gold validation only; retain failed floors and all limitations. No model/threshold tuning from this report.')
    (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('FLORES desarrollo:',sum(v['sentences'] for v in by.values()),'oraciones;',len(by),'idiomas; no test principal',flush=True)
    return result
