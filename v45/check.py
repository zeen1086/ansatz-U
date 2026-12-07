"""Check the V4.5 package: file hashes, then one prediction per bundled cell."""
import hashlib, json
from pathlib import Path
import numpy as np
from predict import predict

HERE = Path(__file__).resolve().parent
files = json.loads((HERE / 'MANIFEST.json').read_text())['files']
for name, digest in files.items():
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
with np.load(HERE / 'audit_inputs.npz') as z:
    for i in range(len(z['names'])):
        v, b, N = predict(str(z[f'kind_{i}']), z[f'spin_{i}'], bool(z[f'lsign_{i}']), z[f'ux_{i}'])
        assert np.isfinite(v).all() and np.isfinite(b).all() and np.isfinite(N).all()
        print(f"{z[f'kind_{i}']:9s} v {v.shape}  B {b.shape}  N {N.shape}")
print('OK')
