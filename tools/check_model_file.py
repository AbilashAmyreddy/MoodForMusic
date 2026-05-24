import os
import traceback

path = 'model.h5'
print('path:', path)
print('exists:', os.path.exists(path))
if os.path.exists(path):
    try:
        size = os.path.getsize(path)
        print('size_bytes:', size)
    except Exception as e:
        print('size_error:', e)

try:
    import h5py
    try:
        with h5py.File(path, 'r') as f:
            print('h5_keys:', list(f.keys()))
    except Exception as e:
        print('h5_load_error:', e)
except Exception as e:
    print('h5py_not_available:', e)

try:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            chunk = fh.read(8192)
            if not chunk:
                break
            h.update(chunk)
    print('sha256:', h.hexdigest())
except Exception as e:
    print('sha256_error:', e)
