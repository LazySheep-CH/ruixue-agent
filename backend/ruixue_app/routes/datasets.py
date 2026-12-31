import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from ruixue_agent.analysis import DatasetError, load_csv, store, summarize
from ruixue_agent.analysis.loader import MAX_BYTES
from ruixue_app.auth import get_current_user
from ruixue_app.routes.uploads import read_upload

logger = logging.getLogger("ruixue.app")
router = APIRouter(prefix="/datasets", tags=["实测数据"])


@router.post("")
async def upload_dataset(
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
) -> dict:
    raw = await read_upload(file, MAX_BYTES)
    try:
        cm, rows = load_csv(raw)
    except DatasetError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    ds_id = store.save(user_id, file.filename or "上传数据.csv", cm, rows)
    logger.info("用户 %s 上传数据集 %s(%d 行)", user_id, ds_id, len(rows))
    return {"dataset_id": ds_id, "filename": file.filename, **summarize(cm, rows)}


@router.get("")
def list_datasets(user_id: str = Depends(get_current_user)) -> dict:
    return {
        "datasets": [
            {
                "dataset_id": d.dataset_id,
                "filename": d.filename,
                "n_rows": d.n_rows,
                "targets": sorted(d.targets),
                "created_at": d.created_at.isoformat(),
            }
            for d in store.list_for(user_id)
        ]
    }


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, user_id: str = Depends(get_current_user)) -> dict:
    if not store.delete_one(dataset_id, user_id):
        raise HTTPException(status_code=404, detail="数据集不存在")
    return {"ok": True}
