import h5py

path = 'model.h5'
with h5py.File(path, 'r') as f:
    if 'model_weights' in f:
        grp = f['model_weights']
        layer_names = list(grp.keys())
        print('num_layers_saved:', len(layer_names))
        for name in layer_names:
            print(name)
    else:
        print('no model_weights group found; keys:', list(f.keys()))
