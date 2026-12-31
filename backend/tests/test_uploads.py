import asyncio
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile

from ruixue_app.routes.uploads import read_upload


def test_upload_accepts_exact_limit():
    file = UploadFile(BytesIO(b"abcd"), size=4)
    assert asyncio.run(read_upload(file, 4)) == b"abcd"


@pytest.mark.parametrize(("size", "bytes_read"), [(10, 0), (None, 5), (2, 5)])
def test_upload_rejects_oversize_without_reading_whole_file(size, bytes_read):
    file = UploadFile(BytesIO(b"0123456789"), size=size)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(read_upload(file, 4))
    assert exc.value.status_code == 413
    assert file.file.tell() == bytes_read
