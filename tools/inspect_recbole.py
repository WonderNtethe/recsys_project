import recbole
import importlib

print('recbole version:', getattr(recbole, '__version__', 'unknown'))
try:
    import recbole.utils as u
    print('recbole.utils file:', getattr(u, '__file__', None))
    print('has load_data_and_model:', hasattr(u, 'load_data_and_model'))
except Exception as e:
    print('failed to import recbole.utils:', e)

candidates = [
    'recbole.utils',
    'recbole.utils.load_data_and_model',
    'recbole.utils.data_utils',
    'recbole.utils.utils',
    'recbole.utils.quick_start',
]
for name in candidates:
    try:
        m = importlib.import_module(name)
        attrs = [a for a in dir(m) if 'load' in a.lower()]
        print(name, 'attrs containing "load":', attrs[:50])
    except Exception as e:
        print('cannot import', name, e)
