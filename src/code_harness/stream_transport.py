"""Bound first SSE data, data-idle time and the absolute node deadline separately."""
import queue
import math
import socket
import threading
import time
from contextlib import contextmanager

@contextmanager
def logged_sse(opener,request,deadline,config,on_close):
    timing={};lines=sse_lines(opener,request,deadline,config,timing)
    try:yield lines,timing
    finally:
        lines.close();on_close(timing)

def seconds(config,key,default):
    value=config.get(key,default)
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:raise ValueError(key+' must be finite positive seconds')
    return float(value)

def sse_lines(opener,request,deadline,config,timing,mode='sse'):
    """Reader daemon isolates blocking headers/readline from the caller's deadline.

    Comments/blank lines never extend the first-data or data-idle deadlines.
    Cancellation shuts down an accessible socket; an in-progress opener/DNS call
    may finish later, but cannot extend the caller or start another request.
    """
    started=time.monotonic();first=seconds(config,'first_data_timeout_seconds',600)
    idle=seconds(config,'stream_idle_timeout_seconds',120)
    events=queue.Queue(maxsize=16);cancel=threading.Event();holder={}
    timing.update(first_data_timeout_seconds=first,stream_idle_timeout_seconds=idle,
        node_seconds_remaining_at_start=max(0,deadline-started),first_data_seconds=None,
        first_content_seconds=None,data_events=0,status='opening',timeout_stage=None)
    def send(kind,value):
        while not cancel.is_set():
            try:events.put((kind,value),timeout=.05);return
            except queue.Full:pass
    def reader():
        try:
            remaining=deadline-time.monotonic()
            if remaining<=0:return
            with opener.open(request,timeout=min(first,remaining)) as response:
                holder['response']=response
                if cancel.is_set():return
                send('headers',time.monotonic())
                if mode=='bytes':
                    read=getattr(response,'read1',None) or response.read
                    source=iter(lambda:read(65536),b'')
                else:source=response
                for line in source:
                    if cancel.is_set():return
                    send('line',line)
            send('eof',None)
        except Exception as exc:send('error',exc)
    def interrupt():
        response=holder.get('response')
        if response is None:return
        try:
            sock=response.fp.raw._sock
            sock.shutdown(socket.SHUT_RDWR)
        except (AttributeError,OSError):pass
        # close() on buffered I/O may contend with a blocked reader. Never block
        # the graph thread during cleanup.
        try:response.close()
        except Exception:pass
    if deadline<=started:raise TimeoutError('Model node deadline before request')
    worker=threading.Thread(target=reader,daemon=True,name='harness-sse-reader');worker.start()
    activity=None
    try:
        while True:
            now=time.monotonic();phase_deadline=started+first if activity is None else activity+idle
            until=min(deadline,phase_deadline)
            if now>=until:
                stage='node_deadline' if deadline<=phase_deadline else 'first_data_timeout' if activity is None else 'stream_idle_timeout'
                timing.update(status='timed_out',timeout_stage=stage)
                raise TimeoutError('Model stream '+stage)
            try:kind,value=events.get(timeout=until-now)
            except queue.Empty:continue
            if kind=='headers':
                timing.update(headers_seconds=value-started,status='waiting_first_data');continue
            if kind=='error':
                timing.update(status='transport_error',error_type=type(value).__name__)
                if isinstance(value,TimeoutError):
                    timing.update(status='timed_out',timeout_stage='node_deadline' if time.monotonic()>=deadline else 'first_data_timeout' if activity is None else 'stream_idle_timeout')
                raise value
            if kind=='eof':timing['status']='eof';break
            if (mode=='bytes' and value) or (value.startswith(b'data:') and value[5:].strip()):
                activity=time.monotonic()
                if timing['first_data_seconds'] is None:timing['first_data_seconds']=activity-started
                timing.update(status='streaming',data_events=timing['data_events']+1)
            yield value
    finally:
        cancel.set();timing['elapsed_seconds']=time.monotonic()-started
        if timing.get('status')=='streaming':timing['status']='client_closed'
        threading.Thread(target=interrupt,daemon=True,name='harness-sse-cleanup').start()

def json_response(opener,request,deadline,config):
    import json
    timing={};parts=[];size=0;chunks=sse_lines(opener,request,deadline,config,timing,mode='bytes')
    try:
        for chunk in chunks:
            size+=len(chunk)
            if size>8_000_000:raise ValueError('Model response too large')
            parts.append(chunk)
    finally:chunks.close()
    result=json.loads(b''.join(parts));result['_harness_transport_timing']=timing
    return result
