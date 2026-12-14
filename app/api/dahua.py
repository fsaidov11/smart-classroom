"""DSS camera diagnostics; stream credentials are never exposed to browser clients."""
import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from app.api.deps import require
from app.dahua import DSSConfigurationError, DSSError, channel_source, dss_error_detail, get_dss_client
from app.vision.sources import probe_source

router = APIRouter(prefix='/dahua', tags=['Dahua DSS integration'])
log = logging.getLogger(__name__)

def dss_http_error(error: Exception, operation: str) -> HTTPException:
    status = 503 if isinstance(error, DSSConfigurationError) else 502
    detail = dss_error_detail(error)
    log.warning('DSS %s failed (%s): %s', operation, status, detail)
    return HTTPException(status, detail)

class ChannelInput(BaseModel):
    channel_id: str = Field(min_length=1, max_length=128)
    stream_type: int | None = Field(default=None, ge=1, le=2)

@router.get('/status', dependencies=[Depends(require('admin'))])
def status():
    try:
        return get_dss_client().status()
    except (DSSError, httpx.HTTPError) as e:
        raise dss_http_error(e, 'status check') from None

@router.post('/probe', dependencies=[Depends(require('admin'))])
def probe(body: ChannelInput):
    try:
        source = channel_source(body.channel_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    try:
        result = probe_source(source, stream_type=body.stream_type)
    except (DSSError, httpx.HTTPError) as e:
        raise dss_http_error(e, 'stream probe') from None
    # Only send frame metadata and sanitized diagnostics to the browser.
    return {'channel_id': body.channel_id, 'stream_opened': bool(result.get('ok', False)),
            'diagnostics': {k:v for k,v in result.items() if k in ('ok','width','height','fps','error')}}

@router.get('/channels', dependencies=[Depends(require('admin'))])
def channels():
    try:
        return get_dss_client().channels()
    except (DSSError, httpx.HTTPError) as e:
        raise dss_http_error(e, 'channel discovery') from None
