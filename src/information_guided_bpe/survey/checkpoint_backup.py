"""Copias locales verificadas de estados de sesión, fuera del scratch de GPU.

El origen debe estar detenido (o ser un staging de rsync tras la sesión). Se
publica el manifiesto solo al terminar la copia íntegra. Un fallo conserva el
último respaldo verificado; no se borra ni modifica el origen.
"""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import tempfile
import uuid

from .scale_run import file_sha256

FORMAT='scale_checkpoint_backup_v1'
FILES={'started.json','result.json','train_state.pt','model.pt','token_losses.npz','doc_bits.npz','comparison.json'}


def backup(source:Path,destination:Path,*,config_path:Path|None=None,retain_generations:int=2)->dict:
    """Copiar archivos reanudables y de corte; verificar identidad y carga segura.

    Los directorios de generación son inmutables. Tras publicar una copia
    verificada se conservan las últimas generaciones (dos por defecto); solo
    se retiran directorios propios con manifiesto válido del mismo origen.
    No se copian corpus/streams/logs/credenciales ni se modifica el origen.
    """
    import torch
    if type(retain_generations) is not int or retain_generations < 2:
        raise ValueError('Conservar al menos dos generaciones verificadas')
    source,destination=Path(source).resolve(strict=True),Path(destination).resolve()
    if destination==source or source in destination.parents or destination in source.parents:
        raise ValueError('Origen y respaldo deben ser directorios separados')
    cells=sorted(p for p in source.iterdir() if p.is_dir() and not p.is_symlink()
                 and ((p/'train_state.pt').exists() or (p/'result.json').exists()))
    if not cells:raise ValueError('No hay celdas con estado o resultado para respaldar')
    destination.mkdir(parents=True,exist_ok=True)
    latest=destination/'latest.json'
    previous={}
    if latest.exists():
        old=json.loads(latest.read_text());previous=old
        if old.get('format')!=FORMAT or old.get('source')!=str(source):
            raise ValueError('Destino pertenece a otro contrato/origen')
    staging=Path(tempfile.mkdtemp(prefix='.backup_part_',dir=destination));entries=[]
    try:
        for cell in cells:
            if (cell/'train_state.pt').exists():
                if not (cell/'started.json').exists():raise ValueError('Estado sin identidad de corrida')
                state=torch.load(cell/'train_state.pt',map_location='cpu',weights_only=True)
                if not {'identity','model','optimizer','counters'}<=set(state):raise ValueError('Estado incompleto')
                del state
            if (cell/'result.json').exists():
                result=json.loads((cell/'result.json').read_text())
                if file_sha256(cell/'model.pt')!=result['train']['checkpoint_sha256']:raise ValueError('Checkpoint final alterado')
            for path in sorted(cell.rglob('*')):
                relative=path.relative_to(source)
                if ('previous_attempts' in relative.parts or path.is_symlink() or not path.is_file()
                        or path.name not in FILES):continue
                digest=file_sha256(path);target=staging/relative;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,target)
                if file_sha256(target)!=digest or file_sha256(path)!=digest:raise ValueError('Origen cambió durante el respaldo')
                entries.append(dict(path=str(relative),bytes=target.stat().st_size,sha256=digest))
        if config_path is not None:
            config_path=Path(config_path);target=staging/'run_config.json';shutil.copyfile(config_path,target)
            entries.append(dict(path='run_config.json',bytes=target.stat().st_size,sha256=file_sha256(target)))
        name='generation_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
        manifest=dict(format=FORMAT,created_at_utc=datetime.now(timezone.utc).isoformat(),source=str(source),
                      generation=name,retained_generations=[name,*previous.get('retained_generations',[previous['generation']] if previous else [])][:retain_generations],
                      cells=len(cells),files=entries,restore='Copy generation files to a fresh run root; rebuild streams from pinned inputs if absent')
        (staging/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        staging.rename(destination/name)
        part=destination/'latest.json.part';part.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');part.replace(latest)
        owned=[]
        for folder in destination.glob('generation_*'):
            if folder.is_symlink() or not (folder/'manifest.json').is_file():continue
            old=json.loads((folder/'manifest.json').read_text())
            if old.get('format')==FORMAT and old.get('source')==str(source):owned.append(folder)
        # Orden de publicación, no orden lexicográfico de UUID/fecha.
        # La generación recién confirmada nunca se elimina por empates de reloj.
        retained=set(manifest['retained_generations'])
        for folder in owned:
            if folder.name not in retained:shutil.rmtree(folder)
        return manifest
    except BaseException:
        if staging.exists():shutil.rmtree(staging)
        raise
