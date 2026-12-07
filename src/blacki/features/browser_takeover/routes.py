"""FastAPI routes for private Agent Browser pair browsing."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable
from typing import Any, TypeGuard
from urllib.parse import urlsplit

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from .config import format_origin
from .service import BrowserTakeoverService, get_browser_takeover_service

COOKIE_NAME = "blacki_browser_takeover"
_MAX_INPUT_BYTES = 16 * 1024
_MAX_TEXT_BYTES = 4096
_ALLOWED_MOUSE_EVENTS = frozenset(
    {"mousePressed", "mouseReleased", "mouseMoved", "mouseWheel"}
)
_ALLOWED_MOUSE_BUTTONS = frozenset({"left", "middle", "right", "none"})
_ALLOWED_KEYBOARD_EVENTS = frozenset({"keyDown", "keyUp", "char"})
_ALLOWED_TOUCH_EVENTS = frozenset({"touchStart", "touchMove", "touchEnd"})
_FRAME_METADATA_KEYS = frozenset(
    {
        "deviceWidth",
        "deviceHeight",
        "pageScaleFactor",
        "offsetTop",
        "scrollOffsetX",
        "scrollOffsetY",
        "timestamp",
    }
)
_SECURITY_HEADERS = {
    "Cache-Control": "no-store, max-age=0",
    "Content-Security-Policy": (
        "default-src 'none'; connect-src 'self' ws: wss:; img-src data:; "
        "script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Private browser control</title>
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif}
body{margin:0;background:#111;color:#eee;display:grid;min-height:100vh;
  grid-template-rows:auto 1fr auto}
header,footer{padding:12px;display:flex;gap:12px;align-items:center;background:#191919}
header{justify-content:space-between}#site-info{min-width:0}
#site-info strong{display:block}
#expected,#current{display:block;margin-top:4px;color:#bbb;font-size:12px;
  overflow-wrap:anywhere}
#current.warning{color:#ffcf70;font-weight:650}
#viewport{width:100%;height:100%;object-fit:contain;touch-action:none;
  background:#080808}
#keyboard{flex:1;min-width:0;padding:12px;border-radius:8px;border:1px solid #555;
  background:#222;color:#fff}
button{padding:11px 16px;border:0;border-radius:8px;font-weight:650}
#done{background:#b7f7c2;color:#102414}
#status{color:#bbb;font-size:14px;white-space:nowrap}
</style></head><body>
<header><div id="site-info"><strong>Private browser control</strong>
  <span id="expected">Expected site: verifying...</span>
  <span id="current">Current site: waiting for browser...</span>
</div><span id="status">Connecting...</span></header>
<canvas id="viewport" tabindex="0" aria-label="Remote browser viewport"></canvas>
<footer><input id="keyboard" type="password" autocomplete="off" autocapitalize="none"
  spellcheck="false" placeholder="Tap here for the mobile keyboard">
  <button id="done" type="button">Done</button></footer>
<script>(()=>{
  const $=s=>document.querySelector(s),status=$('#status'),expected=$('#expected');
  const current=$('#current'),canvas=$('#viewport'),kb=$('#keyboard');
  const ctx=canvas.getContext('2d'),touches=new Set();
  let ws,expOrigin='',curOrigin='',meta={deviceWidth:1280,deviceHeight:720};
  const send=v=>{if(ws?.readyState===WebSocket.OPEN)ws.send(JSON.stringify(v));};
  const press=(k,c=k)=>{
    send({type:'input_keyboard',eventType:'keyDown',key:k,code:c});
    send({type:'input_keyboard',eventType:'keyUp',key:k,code:c});
  };
  function renderOrigins(){
    expected.textContent=expOrigin?`Expected site: ${expOrigin}`
      :'Expected site: verifying...';
    if(!curOrigin){
      current.textContent='Current site: waiting for browser...';
      return current.classList.remove('warning');
    }
    const diff=Boolean(expOrigin&&curOrigin!==expOrigin);
    current.classList.toggle('warning',diff);
    current.textContent=`Current site: ${curOrigin}`
      +(diff?' - verify this site before typing sensitive data':'');
  }
  async function redeem(){
    const token=location.hash.slice(1);
    history.replaceState(null,'',location.pathname);
    if(!token)
      throw new Error('This takeover link is missing or has already been used.');
    const res=await fetch(`${location.pathname}/redeem`,{
      method:'POST',credentials:'same-origin',
      headers:{'content-type':'application/json'},body:JSON.stringify({token})
    });
    if(!res.ok)throw new Error('This takeover link is invalid or expired.');
  }
  function connectStream(){
    const proto=location.protocol==='https:'?'wss:':'ws:';
    ws=new WebSocket(`${proto}//${location.host}${location.pathname}/ws`);
    ws.onopen=()=>{
      status.textContent='Connected';
      send({type:'config',maxFps:12,pacing:'ack'});
    };
    ws.onclose=()=>{status.textContent='Disconnected';};
    ws.onmessage=e=>{
      if(typeof e.data!=='string')return;
      let m;try{m=JSON.parse(e.data);}catch{return;}
      if(m.type==='takeover_meta'){
        expOrigin=m.expectedOrigin||'';return renderOrigins();
      }
      if(m.type==='navigation'){curOrigin=m.origin||'';return renderOrigins();}
      if(m.type==='frame'){
        meta=m.metadata||meta;
        const img=new Image();
        img.onload=()=>{
          canvas.width=img.width;canvas.height=img.height;ctx.drawImage(img,0,0);
          if(m.seq!==undefined)send({type:'ack',seq:m.seq});
        };
        img.src=`data:image/jpeg;base64,${m.data}`;
      }
    };
  }
  function pt(e){
    const r=canvas.getBoundingClientRect(),sw=canvas.width||meta.deviceWidth;
    const sh=canvas.height||meta.deviceHeight;
    if(!r.width||!r.height||!sw||!sh)return null;
    const s=Math.min(r.width/sw,r.height/sh),w=sw*s,h=sh*s;
    const lx=e.clientX-(r.left+(r.width-w)/2),ly=e.clientY-(r.top+(r.height-h)/2);
    return(lx<0||ly<0||lx>w||ly>h)?null
      :{x:lx*meta.deviceWidth/w,y:ly*meta.deviceHeight/h};
  }
  const touchEnd=e=>{
    if(e.pointerType==='touch'&&touches.delete(e.pointerId))
      send({type:'input_touch',eventType:'touchEnd',touchPoints:[]});
  };
  canvas.addEventListener('pointerdown',e=>{
    const p=pt(e);if(!p)return;e.preventDefault();
    if(e.pointerType==='touch'){
      touches.add(e.pointerId);canvas.setPointerCapture?.(e.pointerId);
      return send({type:'input_touch',eventType:'touchStart',
        touchPoints:[{x:p.x,y:p.y,id:e.pointerId}]});
    }
    send({type:'input_mouse',eventType:'mousePressed',x:p.x,y:p.y,
      button:'left',clickCount:1});
  });
  canvas.addEventListener('pointermove',e=>{
    if(e.pointerType!=='touch'||!touches.has(e.pointerId))return;
    const p=pt(e);if(!p)return;e.preventDefault();
    send({type:'input_touch',eventType:'touchMove',
      touchPoints:[{x:p.x,y:p.y,id:e.pointerId}]});
  });
  canvas.addEventListener('pointerup',e=>{
    e.preventDefault();
    if(e.pointerType==='touch')return touchEnd(e);
    const p=pt(e);if(!p)return;
    send({type:'input_mouse',eventType:'mouseReleased',x:p.x,y:p.y,
      button:'left',clickCount:1});
    canvas.focus();
  });
  canvas.addEventListener('pointercancel',touchEnd);
  canvas.addEventListener('wheel',e=>{
    const p=pt(e);if(!p)return;e.preventDefault();
    send({type:'input_mouse',eventType:'mouseWheel',x:p.x,y:p.y,
      deltaX:e.deltaX,deltaY:e.deltaY});
  },{passive:false});
  canvas.addEventListener('keydown',e=>{e.preventDefault();press(e.key,e.code);});
  kb.addEventListener('beforeinput',e=>{
    e.preventDefault();
    if(e.inputType==='deleteContentBackward')press('Backspace','Backspace');
    else if(e.data)for(const c of e.data)press(c,c);
    kb.value='';
  });
  kb.addEventListener('keydown',e=>{
    if(e.key==='Enter'||e.key==='Tab'){e.preventDefault();press(e.key,e.code);}
  });
  $('#done').addEventListener('click',async()=>{
    const res=await fetch(`${location.pathname}/complete`,
      {method:'POST',credentials:'same-origin'});
    if(res.ok){
      status.textContent='Control returned. You can close this page.';
      kb.disabled=true;ws?.close();
    }else status.textContent='Session expired.';
  });
  redeem().then(connectStream).catch(err=>{status.textContent=err.message;});
})();</script></body></html>"""


def _service() -> BrowserTakeoverService | None:
    return get_browser_takeover_service()


def _origin_service(request: Request | WebSocket) -> BrowserTakeoverService | None:
    service = _service()
    if service is None or request.headers.get("origin") != service.config.public_origin:
        return None
    return service


def _private_response(content: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(content, status_code=status_code, headers=_SECURITY_HEADERS)


def _invalid_response() -> JSONResponse:
    return _private_response({"status": "invalid"}, status_code=404)


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _bounded_number(value: Any, *, limit: float = 100_000.0) -> bool:
    return _is_number(value) and -limit <= value <= limit


def _optional_int_between(value: Any, low: int, high: int) -> bool:
    return value is None or (_is_int(value) and low <= value <= high)


def _only_keys(payload: dict[str, Any], allowed: frozenset[str]) -> bool:
    return all(key in allowed for key in payload)


def _short_string(value: Any, *, max_bytes: int = 128) -> bool:
    return isinstance(value, str) and len(value.encode()) <= max_bytes


def _valid_ack(payload: dict[str, Any]) -> bool:
    seq = payload.get("seq")
    return (
        _only_keys(payload, frozenset({"type", "seq"}))
        and _is_int(seq)
        and 0 <= seq <= 2**53 - 1
    )


def _valid_config(payload: dict[str, Any]) -> bool:
    pacing = payload.get("pacing")
    return (
        _only_keys(payload, frozenset({"type", "maxFps", "pacing"}))
        and ("maxFps" in payload or "pacing" in payload)
        and _optional_int_between(payload.get("maxFps"), 0, 120)
        and (pacing is None or pacing == "ack")
    )


def _valid_keyboard(payload: dict[str, Any]) -> bool:
    event_type = payload.get("eventType")
    if (
        not _only_keys(
            payload,
            frozenset({"type", "eventType", "key", "code", "text", "modifiers"}),
        )
        or event_type not in _ALLOWED_KEYBOARD_EVENTS
        or not _optional_int_between(payload.get("modifiers"), 0, 15)
    ):
        return False
    if event_type == "char":
        text = payload.get("text")
        return (
            isinstance(text, str)
            and bool(text)
            and len(text.encode()) <= _MAX_TEXT_BYTES
        )
    key, code = payload.get("key"), payload.get("code")
    return _short_string(key) and bool(key) and (code is None or _short_string(code))


def _valid_mouse(payload: dict[str, Any]) -> bool:
    event_type = payload.get("eventType")
    button = payload.get("button")
    if (
        not _only_keys(
            payload,
            frozenset(
                {
                    "type",
                    "eventType",
                    "x",
                    "y",
                    "button",
                    "clickCount",
                    "deltaX",
                    "deltaY",
                    "modifiers",
                }
            ),
        )
        or event_type not in _ALLOWED_MOUSE_EVENTS
        or not (_bounded_number(payload.get("x")) and _bounded_number(payload.get("y")))
        or not _optional_int_between(payload.get("modifiers"), 0, 15)
        or (button is not None and button not in _ALLOWED_MOUSE_BUTTONS)
        or not _optional_int_between(payload.get("clickCount"), 0, 3)
    ):
        return False
    if event_type == "mouseWheel":
        return (
            ("deltaX" in payload or "deltaY" in payload)
            and ("deltaX" not in payload or _bounded_number(payload.get("deltaX")))
            and ("deltaY" not in payload or _bounded_number(payload.get("deltaY")))
        )
    return True


def _valid_touch_point(point: Any) -> bool:
    return (
        isinstance(point, dict)
        and _only_keys(point, frozenset({"x", "y", "id"}))
        and _bounded_number(point.get("x"))
        and _bounded_number(point.get("y"))
        and _optional_int_between(point.get("id"), 0, 2**31 - 1)
    )


def _valid_touch(payload: dict[str, Any]) -> bool:
    event_type = payload.get("eventType")
    points = payload.get("touchPoints")
    return (
        _only_keys(payload, frozenset({"type", "eventType", "touchPoints"}))
        and event_type in _ALLOWED_TOUCH_EVENTS
        and isinstance(points, list)
        and len(points) <= 10
        and (event_type == "touchEnd" or bool(points))
        and all(_valid_touch_point(point) for point in points)
    )


_CLIENT_MESSAGE_VALIDATORS: dict[str, Callable[[dict[str, Any]], bool]] = {
    "ack": _valid_ack,
    "config": _valid_config,
    "input_keyboard": _valid_keyboard,
    "input_mouse": _valid_mouse,
    "input_touch": _valid_touch,
}


def _valid_client_message(message: str) -> bool:
    if len(message.encode()) > _MAX_INPUT_BYTES:
        return False
    try:
        payload = json.loads(message)
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    msg_type = payload.get("type")
    validator = (
        _CLIENT_MESSAGE_VALIDATORS.get(msg_type) if isinstance(msg_type, str) else None
    )
    return validator is not None and validator(payload)


def _normalized_web_origin(url: str) -> str | None:
    try:
        parsed = urlsplit(url)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or host is None:
        return None
    return format_origin(parsed.scheme, host, port)


def _compact_json(value: dict[str, Any]) -> str:
    return json.dumps(value, separators=(",", ":"))


def _safe_server_message(message: str) -> str | None:
    try:
        payload = json.loads(message)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    msg_type = payload.get("type")
    if msg_type == "frame":
        data = payload.get("data")
        if not isinstance(data, str):
            return None
        safe: dict[str, Any] = {"type": "frame", "data": data}
        if _is_int(seq := payload.get("seq")) and seq >= 0:
            safe["seq"] = seq
        if isinstance(metadata := payload.get("metadata"), dict):
            safe_meta = {
                k: v
                for k, v in metadata.items()
                if k in _FRAME_METADATA_KEYS and _is_number(v)
            }
            if safe_meta:
                safe["metadata"] = safe_meta
        return _compact_json(safe)
    if msg_type == "status" and isinstance(connected := payload.get("connected"), bool):
        return _compact_json({"type": "status", "connected": connected})
    if (
        msg_type == "url"
        and isinstance(url := payload.get("url"), str)
        and (origin := _normalized_web_origin(url))
    ):
        return _compact_json({"type": "navigation", "origin": origin})
    return None


def create_browser_takeover_router() -> APIRouter:
    """Create routes without exposing upstream sandbox endpoints to the client."""
    router = APIRouter(prefix="/browser-takeover")

    @router.get("", response_class=HTMLResponse)
    async def takeover_page() -> HTMLResponse:
        if _service() is None:
            return HTMLResponse("Not found", status_code=404)
        return HTMLResponse(_PAGE, headers=_SECURITY_HEADERS)

    @router.post("/redeem")
    async def redeem(request: Request) -> Response:
        service = _origin_service(request)
        if service is None:
            return _invalid_response()
        token = ""
        try:
            raw_body = await request.body()
            if len(raw_body) > 4096:
                return _invalid_response()
            body = json.loads(raw_body)
            if isinstance(body, dict) and isinstance(body.get("token"), str):
                token = body["token"]
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
        browser_token = await service.redeem(token)
        if browser_token is None:
            return _invalid_response()
        response = _private_response({"status": "ready"})
        response.set_cookie(
            COOKIE_NAME,
            browser_token,
            httponly=True,
            secure=service.config.secure_cookie,
            samesite="strict",
            max_age=service.config.ttl_seconds,
            path="/browser-takeover",
        )
        return response

    @router.post("/complete")
    async def complete(request: Request) -> Response:
        service = _origin_service(request)
        if service is None or not await service.complete(
            request.cookies.get(COOKIE_NAME)
        ):
            return _invalid_response()
        response = _private_response({"status": "complete"})
        response.delete_cookie(COOKIE_NAME, path="/browser-takeover")
        return response

    @router.websocket("/ws")
    async def browser_stream(websocket: WebSocket) -> None:
        service = _origin_service(websocket)
        session = (
            None
            if service is None
            else await service.authorize(websocket.cookies.get(COOKIE_NAME))
        )
        if session is None:
            await websocket.close(code=4401)
            return
        await websocket.accept()
        await websocket.send_json(
            {"type": "takeover_meta", "expectedOrigin": session.expected_origin}
        )
        try:
            async with connect(
                session.upstream_url,
                additional_headers=session.upstream_headers,
                max_size=8 * 1024 * 1024,
            ) as upstream:

                async def from_browser() -> None:
                    async for message in upstream:
                        if isinstance(message, bytes):
                            await websocket.send_bytes(message)
                        elif (
                            safe_message := _safe_server_message(message)
                        ) is not None:
                            await websocket.send_text(safe_message)

                async def from_user() -> None:
                    while True:
                        message = await websocket.receive_text()
                        if _valid_client_message(message):
                            await upstream.send(message)

                tasks = {
                    asyncio.create_task(from_browser()),
                    asyncio.create_task(from_user()),
                }
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*done, *pending, return_exceptions=True)
        except (ConnectionClosed, WebSocketDisconnect):
            return
        except Exception:
            await websocket.close(code=1011)

    return router
