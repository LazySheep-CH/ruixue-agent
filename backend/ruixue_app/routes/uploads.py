from fastapi import HTTPException, UploadFile


async def read_upload(file: UploadFile, limit: int) -> bytes:
    """大小未知时最多多读一个字节，避免把超限文件完整载入内存。"""
    detail = f"文件超过 {limit // 1024 // 1024}MB 上限"
    if file.size is not None and file.size > limit:
        raise HTTPException(status_code=413, detail=detail)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=detail)
    return data
