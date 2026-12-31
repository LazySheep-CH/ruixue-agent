import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from ruixue_app.auth import get_current_user
from ruixue_app.routes.uploads import read_upload

logger = logging.getLogger("ruixue.app")
router = APIRouter(prefix="/kb/docs", tags=["个人知识库"])


@router.post("")
async def upload_kb_doc(
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user),
) -> dict:
    from ruixue_agent import userkb

    raw = await read_upload(file, userkb.MAX_DOC_BYTES)
    try:
        info = userkb.ingest(user_id, file.filename or "文档", raw)
    except userkb.UserKbError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    logger.info("用户 %s 入库资料 %s", user_id, info["doc_id"])
    return info


@router.get("")
def list_kb_docs(user_id: str = Depends(get_current_user)) -> dict:
    from ruixue_agent import userkb

    return {
        "docs": [
            {
                "doc_id": d.doc_id,
                "filename": d.filename,
                "n_chunks": d.n_chunks,
                "created_at": d.created_at.isoformat(),
            }
            for d in userkb.list_docs(user_id)
        ]
    }


@router.delete("/{doc_id}")
def delete_kb_doc(doc_id: str, user_id: str = Depends(get_current_user)) -> dict:
    from ruixue_agent import userkb

    if not userkb.delete_doc(user_id, doc_id):
        raise HTTPException(status_code=404, detail="资料不存在")
    return {"ok": True}
