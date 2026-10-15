#!/usr/bin/env python3
import urllib.request
import json
import uuid
from pathlib import Path

def post_multipart(url, fields, files):
    boundary = uuid.uuid4().hex
    body = bytearray()
    
    for key, value in fields.items():
        body.extend(f'--{boundary}\r\n'.encode('utf-8'))
        body.extend(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode('utf-8'))
        body.extend(f'{value}\r\n'.encode('utf-8'))
        
    for key, filename, content in files:
        body.extend(f'--{boundary}\r\n'.encode('utf-8'))
        body.extend(f'Content-Disposition: form-data; name="{key}"; filename="{filename}"\r\n'.encode('utf-8'))
        body.extend(b'Content-Type: application/octet-stream\r\n\r\n')
        body.extend(content)
        body.extend(b'\r\n')
        
    body.extend(f'--{boundary}--\r\n'.encode('utf-8'))
    
    req = urllib.request.Request(
        url,
        data=bytes(body),
        headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode('utf-8'))

if __name__ == '__main__':
    url = "http://127.0.0.1:8000/verify"
    
    gen1 = Path("processed/processed/test/genuine/002_002_01.PNG")
    gen2 = Path("processed/processed/test/genuine/002_002_02.PNG")
    forg1 = Path("processed/processed/test/forged/002_0108002_01.png")
    
    print("Testing Genuine Pair via API...")
    res_gen = post_multipart(url, {}, [
        ("reference", gen1.name, gen1.read_bytes()),
        ("questioned", gen2.name, gen2.read_bytes())
    ])
    print("Genuine Response:", json.dumps(res_gen, indent=2))
    
    print("\nTesting Forged Pair via API...")
    res_forg = post_multipart(url, {}, [
        ("reference", gen1.name, gen1.read_bytes()),
        ("questioned", forg1.name, forg1.read_bytes())
    ])
    print("Forged Response:", json.dumps(res_forg, indent=2))
