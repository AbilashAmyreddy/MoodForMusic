import sys
modules = ['tensorflow', 'h5py', 'cv2', 'spotipy', 'pandas', 'numpy', 'PIL']
for m in modules:
    try:
        mod = __import__(m)
        try:
            ver = getattr(mod, '__version__', 'unknown')
        except Exception:
            ver = 'unknown'
        print(m, 'OK', ver)
    except Exception as e:
        print(m, 'ERROR', e)
        sys.exit(1)
print('All imports OK')
